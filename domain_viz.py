#!/usr/bin/env python3
"""
Domain Visualization Tool (domain_viz.py)

A consolidated tool for:
1. Cleaning InterProScan results (clean-data)
2. Visualizing domains for single genes (plot-gene)
3. Visualizing domains mapped onto an alignment (plot-alignment)

Author: Antigravity (Google DeepMind)
Date: 2025-05-14
"""

import argparse
import sys
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import seaborn as sns
from Bio import AlignIO
from difflib import SequenceMatcher
import re
from matplotlib.lines import Line2D

# ==========================================
# SHARED UTILITIES
# ==========================================

from matplotlib.path import Path

def get_rounded_rect_path(x, y, w, h, rx, ry):
    """Generate a rounded rectangle path"""
    # Ensure radii don't exceed dimensions
    rx = min(rx, w / 2)
    ry = min(ry, h / 2)
    
    # Vertices and codes for a rounded rectangle
    verts = [
        (x + rx, y),           # Start bottom edge (after corner)
        (x + w - rx, y),       # End bottom edge (before corner)
        (x + w, y),            # Control point bottom-right
        (x + w, y + ry),       # End bottom-right corner
        (x + w, y + h - ry),   # End right edge
        (x + w, y + h),        # Control point top-right
        (x + w - rx, y + h),   # End top-right corner
        (x + rx, y + h),       # End top edge
        (x, y + h),            # Control point top-left
        (x, y + h - ry),       # End top-left corner
        (x, y + ry),           # End left edge
        (x, y),                # Control point bottom-left
        (x + rx, y),           # End bottom-left corner (close)
    ]
    
    codes = [
        Path.MOVETO,
        Path.LINETO,
        Path.CURVE3,
        Path.LINETO,
        Path.LINETO,
        Path.CURVE3,
        Path.LINETO,
        Path.LINETO,
        Path.CURVE3,
        Path.LINETO,
        Path.LINETO,
        Path.CURVE3,
        Path.LINETO
    ]
    return Path(verts, codes)

def setup_logging(verbose=False):
    """Simple logging setup"""
    # For now, we'll just use print, but this placeholder allows for future expansion
    pass

def load_interproscan_data(filepath):
    """Robustly load InterProScan TSV data"""
    print(f"Loading InterProScan data: {filepath}")
    if not os.path.exists(filepath):
        print(f"Error: File not found: {filepath}")
        sys.exit(1)
        
    # Standard InterProScan columns
    columns = [
        'protein_id', 'md5', 'length', 'database', 'accession', 
        'description', 'start', 'end', 'evalue', 'status', 
        'date', 'interpro_accession', 'interpro_description', 'go_terms', 'pathways'
    ]
    
    # Detect separator
    try:
        with open(filepath, 'r') as f:
            first_line = f.readline()
            if '\t' in first_line:
                sep = '\t'
            elif ',' in first_line:
                sep = ','
            else:
                sep = '\t' # Default
    except:
        sep = '\t'

    try:
        # Try loading with standard columns (no header)
        df = pd.read_csv(filepath, sep=sep, header=None, names=columns)
        
        # Check if first row is actually a header
        if str(df.iloc[0]['start']).lower() == 'start':
            df = pd.read_csv(filepath, sep=sep)
            
    except Exception as e:
        print(f"Warning: Failed to load with standard columns. Error: {e}")
        print("Attempting to infer columns...")
        try:
            df = pd.read_csv(filepath, sep=sep)
        except Exception as e2:
            print(f"Error: Failed to load file. Error: {e2}")
            sys.exit(1)
            
    # Normalize column names to lowercase
    df.columns = [c.lower() for c in df.columns]
    
    print(f"Loaded {len(df)} annotations for {df['protein_id'].nunique()} unique genes.")
    return df

# ==========================================
# SUBCOMMAND: CLEAN-DATA
# ==========================================

def similarity(a, b):
    """Calculate similarity ratio between two strings"""
    return SequenceMatcher(None, str(a).lower(), str(b).lower()).ratio()

def normalize_name(name):
    """Normalize name for comparison"""
    if pd.isna(name) or name == '':
        return ''
    name = str(name).lower()
    name = re.sub(r'[^a-zA-Z\s]', '', name)
    name = re.sub(r'\s+', ' ', name).strip()
    return name

def extract_domain_keywords(description):
    """Extract meaningful keywords from domain description"""
    if pd.isna(description) or description == '':
        return set()
    stop_words = {'domain', 'family', 'protein', 'region', 'motif', 'repeat', 'helix', 'sheet', 'loop', 'signal'}
    desc = normalize_name(description)
    words = desc.split()
    keywords = {word for word in words if len(word) > 2 and word not in stop_words}
    return keywords

def check_similarity_overlap(row1, row2, position_threshold=50, name_similarity_threshold=0.6):
    """Check if two annotations are similar (spatial + semantic)"""
    spatial_overlap = (row1['end'] >= row2['start'] and row1['start'] <= row2['end'])
    distance = min(abs(row1['start'] - row2['end']), abs(row2['start'] - row1['end']))
    close_proximity = distance <= position_threshold
    
    name1 = normalize_name(row1['description'])
    name2 = normalize_name(row2['description'])
    name_sim = similarity(name1, name2)
    
    keywords1 = extract_domain_keywords(row1['description'])
    keywords2 = extract_domain_keywords(row2['description'])
    
    if keywords1 or keywords2:
        common = keywords1.intersection(keywords2)
        total = keywords1.union(keywords2)
        keyword_sim = len(common) / len(total) if total else 0
    else:
        keyword_sim = 0
    
    is_similar = (spatial_overlap or close_proximity) and (name_sim >= name_similarity_threshold or keyword_sim >= 0.3)
    return is_similar

def run_clean_data(args):
    """Execute clean-data subcommand"""
    print("=" * 60)
    print("CLEANING INTERPROSCAN DATA")
    print("=" * 60)
    
    df = load_interproscan_data(args.input)
    
    # 1. Filter Databases
    print("\n--- Filtering Databases ---")
    
    # Default exclusions
    databases_to_remove = ['MobiDBLite', 'TMHMM', 'Phobius']
    
    # Add user exclusions
    if args.exclude_db:
        user_exclusions = [db.strip() for db in args.exclude_db.split(',')]
        print(f"Adding user-defined exclusions: {user_exclusions}")
        databases_to_remove.extend(user_exclusions)
        
    print(f"Databases to remove: {databases_to_remove}")
    df = df[~df['database'].isin(databases_to_remove)]
    
    descriptions_to_remove = [
        'consensus disorder prediction',
        'Region of a membrane-bound protein predicted to be embedded in the membrane.'
    ]
    for desc in descriptions_to_remove:
        df = df[df['description'] != desc]
        
    # We don't strictly filter for "databases_of_interest" anymore to allow flexibility,
    # but we can warn if known useful ones are missing.
    # databases_of_interest = ['SMART', 'SUPERFAMILY', 'ProSiteProfiles', 'PANTHER', 'Pfam', 'Gene3D']
    # df = df[df['database'].isin(databases_of_interest)]
    
    print(f"Retained {len(df)} annotations after database filtering.")
    
    # 2. Remove Empty Descriptions
    print("\n--- Removing Empty Descriptions ---")
    no_desc = (df['description'].isin(['-', '', np.nan])) & (df['interpro_description'].isin(['-', '', np.nan]))
    both_nan = df['description'].isna() & df['interpro_description'].isna()
    to_remove = no_desc | both_nan
    df = df[~to_remove]
    print(f"Retained {len(df)} annotations with valid descriptions.")
    
    # 3. Resolve Similarities
    print("\n--- Resolving Similarities ---")
    priority = {
        'Pfam': 1, 'PANTHER': 2, 'SUPERFAMILY': 3, 
        'Gene3D': 4, 'SMART': 5, 'ProSiteProfiles': 6
    }
    
    annotations_to_remove = set()
    
    # Group by gene to reduce comparisons
    for gene_id, gene_data in df.groupby('protein_id'):
        gene_data = gene_data.sort_values('start')
        rows = gene_data.to_dict('records')
        
        for i in range(len(rows)):
            for j in range(i + 1, len(rows)):
                r1 = rows[i]
                r2 = rows[j]
                
                # Check if either is already marked for removal
                key1 = (r1['protein_id'], r1['database'], r1['start'], r1['end'])
                key2 = (r2['protein_id'], r2['database'], r2['start'], r2['end'])
                
                if key1 in annotations_to_remove or key2 in annotations_to_remove:
                    continue
                
                if check_similarity_overlap(r1, r2):
                    p1 = priority.get(r1['database'], 999)
                    p2 = priority.get(r2['database'], 999)
                    
                    if p1 < p2:
                        annotations_to_remove.add(key2)
                    elif p2 < p1:
                        annotations_to_remove.add(key1)
                    else:
                        # Keep longer
                        len1 = r1['end'] - r1['start']
                        len2 = r2['end'] - r2['start']
                        if len1 >= len2:
                            annotations_to_remove.add(key2)
                        else:
                            annotations_to_remove.add(key1)

    def should_keep(row):
        return (row['protein_id'], row['database'], row['start'], row['end']) not in annotations_to_remove

    df_resolved = df[df.apply(should_keep, axis=1)]
    print(f"Final count after resolving overlaps: {len(df_resolved)}")
    print(f"Removed {len(df) - len(df_resolved)} redundant annotations.")
    
    # Save
    base_name = os.path.splitext(args.input)[0]
    output_path = f"{base_name}_cleaned.tsv"
    df_resolved.to_csv(output_path, sep='\t', index=False)
    print(f"\nSaved cleaned data to: {output_path}")

# ==========================================
# SUBCOMMAND: PLOT-GENE
# ==========================================

def create_domain_plot(df, genes, output_prefix, title="Domain Visualization"):
    """Create domain plot for a list of genes"""
    print(f"\nCreating visualization for {len(genes)} genes...")
    
    if len(genes) == 0:
        print("No genes to plot.")
        return

    # Filter data for these genes
    plot_df = df[df['protein_id'].isin(genes)].copy()
    
    # Remove rows with NaN database
    plot_df = plot_df.dropna(subset=['database'])
    
    if plot_df.empty:
        print("No valid domain data found for these genes.")
        return
    
    # Get unique databases for lanes
    databases = sorted(plot_df['database'].unique())
    db_to_lane = {db: idx for idx, db in enumerate(databases)}
    num_lanes = len(databases)
    
    # Parameters
    colors = sns.color_palette("Set2", max(10, num_lanes))
    sequence_height = 0.4
    domain_height = 2
    domain_gap = 0.5
    y_padding = 0.5  # Reduced padding
    
    # Calculate figure size
    max_length = plot_df['length'].max() if not plot_df.empty else 1000
    fig_width = 12
    # Reduced height multiplier
    fig_height = max(5, len(genes) * 1.5) 
    
    # Calculate aspect ratio for rounded corners
    total_height = (len(genes) + 1) * (sequence_height + domain_height * num_lanes + domain_gap * num_lanes + y_padding)
    x_range = max_length * 1.2 
    x_per_inch = x_range / fig_width
    y_per_inch = total_height / fig_height
    aspect_ratio = x_per_inch / y_per_inch if y_per_inch > 0 else 1
    
    # Target rounding radius in Y data units
    r_y = domain_height * 0.2 # 20% of height
    r_x = r_y * aspect_ratio

    fig, ax = plt.subplots(figsize=(fig_width, fig_height))
    
    for i, gene_id in enumerate(genes):
        gene_data = plot_df[plot_df['protein_id'] == gene_id]
        if gene_data.empty:
            continue
            
        gene_length = gene_data['length'].iloc[0]
        y_seq = (i + 1) * (sequence_height + domain_height * num_lanes + domain_gap * num_lanes + y_padding)
        
        # Draw sequence line
        ax.plot([0, gene_length], [y_seq, y_seq], color='#adb5bd', linewidth=3, zorder=1)
        
        # Gene label
        ax.text(-max_length * 0.01, y_seq, gene_id, va='center', ha='right', fontsize=12, fontweight='bold')
        
        # Draw domains
        for _, row in gene_data.iterrows():
            lane = db_to_lane[row['database']]
            domain_y = y_seq - ((lane + 1) * (domain_height + domain_gap))
            
            # Custom Rounded Rectangle Path
            # Note: domain_y is bottom-left Y for the path
            
            path = get_rounded_rect_path(row['start'], domain_y, row['end'] - row['start'], domain_height, r_x, r_y)
            patch = patches.PathPatch(path, facecolor=colors[lane % len(colors)], edgecolor='white', linewidth=0, zorder=2)
            ax.add_patch(patch)
            
            # Label
            label = row['description'] if row['description'] not in ['-', ''] else row['interpro_description']
            if pd.isna(label): label = row['accession']
            
            # Simple label placement (center)
            ax.text(
                (row['start'] + row['end']) / 2, domain_y + domain_height / 2,
                str(label), # Full label
                ha='center', va='center', fontsize=8, clip_on=True
            )

    # Axis settings
    total_height = (len(genes) + 1) * (sequence_height + domain_height * num_lanes + domain_gap * num_lanes + y_padding)
    ax.set_ylim(0, total_height)
    ax.set_xlim(-max_length*0.1, max_length * 1.1)
    ax.set_xlabel("Position (aa)", fontsize=12, fontweight='bold')
    ax.set_yticks([])
    ax.set_title(title, fontsize=14, fontweight='bold')
    
    # Clean spines
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.spines['bottom'].set_visible(True)
    
    # Legend
    legend_elements = [Line2D([0], [0], color='#adb5bd', linewidth=3, label='Sequence')]
    for db, lane in db_to_lane.items():
        legend_elements.append(patches.Patch(facecolor=colors[lane % len(colors)], label=db))
        
    ax.legend(handles=legend_elements, loc='upper left', bbox_to_anchor=(1.02, 1.0))
    
    plt.tight_layout()
    plt.savefig(f"{output_prefix}.pdf", dpi=300, bbox_inches='tight')
    plt.savefig(f"{output_prefix}.svg", dpi=300, bbox_inches='tight')
    print(f"Saved plots: {output_prefix}.pdf/svg")
    plt.close()

def run_plot_gene(args):
    """Execute plot-gene subcommand"""
    print("=" * 60)
    print("PLOTTING GENE DOMAINS")
    print("=" * 60)
    
    df = load_interproscan_data(args.interpro)
    
    # Load genes info if provided
    if os.path.exists(args.genes_info):
        print(f"Loading genes info: {args.genes_info}")
        genes_df = pd.read_csv(args.genes_info)
        
        # Check for expected columns
        if 'gene_id' in genes_df.columns and 'module' in genes_df.columns:
            # Map modules
            gene_to_module = dict(zip(genes_df['gene_id'], genes_df['module']))
            df['module'] = df['protein_id'].map(gene_to_module)
            
            # Plot by module
            modules = df['module'].dropna().unique()
            for module in modules:
                module_genes = df[df['module'] == module]['protein_id'].unique()
                create_domain_plot(df, module_genes, f"{args.output_prefix}_{module}", title=f"Module: {module}")
        else:
            print("Warning: genes_info file missing 'gene_id' or 'module' columns. Plotting all genes together.")
            genes = df['protein_id'].unique()
            create_domain_plot(df, genes, args.output_prefix)
    else:
        print(f"Genes info file not found: {args.genes_info}")
        genes = df['protein_id'].unique()
        create_domain_plot(df, genes, args.output_prefix)

# ==========================================
# SUBCOMMAND: PLOT-ALIGNMENT
# ==========================================

def ungapped_to_aln_pos(aligned_seq, ungapped_start, ungapped_end):
    """Map ungapped positions to alignment positions"""
    ungapped_pos = 0
    aln_start = None
    aln_end = None
    for aln_pos, aa in enumerate(aligned_seq):
        if aa != "-":
            ungapped_pos += 1
        if ungapped_pos == ungapped_start and aln_start is None:
            aln_start = aln_pos
        if ungapped_pos == ungapped_end:
            aln_end = aln_pos
            break
    if aln_end is None:
        aln_end = len(aligned_seq)
    else:
        aln_end += 1
    return aln_start, aln_end

def run_plot_alignment(args):
    """Execute plot-alignment subcommand"""
    print("=" * 60)
    print("PLOTTING ALIGNMENT DOMAINS")
    print("=" * 60)
    
    # Load Alignment
    print(f"Loading alignment: {args.alignment}")
    try:
        alignment = AlignIO.read(args.alignment, "fasta")
    except:
        try:
            alignment = AlignIO.read(args.alignment, "clustal")
        except Exception as e:
            print(f"Error loading alignment: {e}")
            return

    print(f"Loaded alignment with {len(alignment)} sequences.")
    
    # Load InterProScan
    df = load_interproscan_data(args.interpro)
    
    # Remove rows with NaN database (Fixes "nan" in legend)
    df = df.dropna(subset=['database'])
    
    # Parameters
    databases = sorted(df['database'].unique())
    db_to_lane = {db: idx for idx, db in enumerate(databases)}
    num_lanes = len(databases)
    
    colors = sns.color_palette("Set2", max(10, num_lanes))
    sequence_height = 0.4
    domain_height = 0.3
    domain_gap = 0.15
    y_padding = 1
    
    # Figure
    fig, ax = plt.subplots(figsize=(15, len(alignment) * 2))
    
    # Calculate aspect ratio for rounded corners
    total_height = (len(alignment) + 1) * (sequence_height + domain_height * num_lanes + domain_gap * num_lanes + y_padding)
    x_range = len(alignment[0]) + 25 # Based on xlim (-20, len + 5)
    x_per_inch = x_range / 15 # fig_width is 15
    y_per_inch = total_height / (len(alignment) * 2) # fig_height is len * 2
    aspect_ratio = x_per_inch / y_per_inch if y_per_inch > 0 else 1
    
    # Target rounding radius in Y data units
    r_y = domain_height * 0.2
    r_x = r_y * aspect_ratio
    
    for i, record in enumerate(alignment):
        seq = str(record.seq)
        y_seq = (i + 1) * (sequence_height + domain_height * num_lanes + domain_gap * num_lanes + y_padding)
        
        # Dotted line for gaps
        ax.plot([0, len(seq)], [y_seq + sequence_height/2, y_seq + sequence_height/2], 
                color='#888888', linestyle='dotted', linewidth=1, zorder=0)
        
        # Sequence blocks
        for pos, aa in enumerate(seq):
            if aa != "-":
                ax.add_patch(patches.Rectangle((pos, y_seq), 1, sequence_height, 
                                             facecolor='lightgray', edgecolor='none', zorder=1))
        
        # Label
        ax.text(-15, y_seq + sequence_height/2, record.id, va='center', ha='right', fontsize=9, fontweight='bold')
        
        # Domains
        gene_domains = df[df['protein_id'] == record.id].reset_index(drop=True)
        for _, row in gene_domains.iterrows():
            aln_start, aln_end = ungapped_to_aln_pos(seq, row['start'], row['end'])
            if aln_start is None: continue
            
            lane = db_to_lane[row['database']]
            domain_y = y_seq - ((lane + 1) * (domain_height + domain_gap))
            
            # Custom Rounded Rectangle Path
            path = get_rounded_rect_path(aln_start, domain_y, aln_end - aln_start, domain_height, r_x, r_y)
            patch = patches.PathPatch(path, facecolor=colors[lane % len(colors)], edgecolor='none', linewidth=0.8, zorder=2)
            ax.add_patch(patch)
            
            # Label - Full name
            label = row['description'] if row['description'] not in ['-', ''] else row['interpro_description']
            if pd.isna(label): label = row['accession']
            
            ax.text(
                (aln_start + aln_end) / 2, domain_y + domain_height / 2,
                str(label), # Full label
                ha='center', va='center', fontsize=6, clip_on=True
            )
            
    # Axis
    ax.set_ylim(0, (len(alignment) + 1) * (sequence_height + domain_height * num_lanes + domain_gap * num_lanes + y_padding))
    ax.set_xlim(-20, len(alignment[0]) + 5)
    ax.set_xlabel("Alignment Position (including gaps)", fontsize=11)
    ax.set_yticks([])
    ax.set_title("Protein Alignment with Domains", fontsize=13)
    
    # Clean spines
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.spines['bottom'].set_visible(True)
    
    # Legend
    legend_elements = [patches.Patch(facecolor='lightgray', label='Sequence')]
    for db, lane in db_to_lane.items():
        legend_elements.append(patches.Patch(facecolor=colors[lane % len(colors)], label=db))
        
    ax.legend(handles=legend_elements, loc='upper right', bbox_to_anchor=(1.0, 1.0))
    
    plt.tight_layout()
    plt.savefig(f"{args.output_prefix}.pdf", dpi=300)
    plt.savefig(f"{args.output_prefix}.svg", dpi=300)
    print(f"Saved plots: {args.output_prefix}.pdf/svg")
    plt.close()

# ==========================================
# MAIN
# ==========================================

def main():
    parser = argparse.ArgumentParser(description="Domain Visualization Tool")
    subparsers = parser.add_subparsers(dest='command', help='Subcommands')
    
    # Clean Data Parser
    clean_parser = subparsers.add_parser('clean-data', help='Clean and filter InterProScan results')
    clean_parser.add_argument('input', help='Input InterProScan TSV file')
    clean_parser.add_argument('--exclude-db', help='Comma-separated list of databases to exclude (e.g., "Pfam,Gene3D")')
    
    # Plot Gene Parser
    gene_parser = subparsers.add_parser('plot-gene', help='Visualize domains for single genes')
    gene_parser.add_argument('interpro', help='InterProScan file (TSV or CSV)')
    gene_parser.add_argument('genes_info', help='Genes info file (CSV) with module info')
    gene_parser.add_argument('--output-prefix', default='gene_plot', help='Output prefix')
    
    # Plot Alignment Parser
    aln_parser = subparsers.add_parser('plot-alignment', help='Visualize domains on alignment')
    aln_parser.add_argument('alignment', help='Alignment file (FASTA/Clustal)')
    aln_parser.add_argument('interpro', help='InterProScan file (TSV)')
    aln_parser.add_argument('--output-prefix', default='alignment_plot', help='Output prefix')
    
    args = parser.parse_args()
    
    if args.command == 'clean-data':
        run_clean_data(args)
    elif args.command == 'plot-gene':
        run_plot_gene(args)
    elif args.command == 'plot-alignment':
        run_plot_alignment(args)
    else:
        parser.print_help()

if __name__ == "__main__":
    main()
