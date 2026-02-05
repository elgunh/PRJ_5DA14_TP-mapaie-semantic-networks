"""
Generate institutions_groups.csv mapping each Institution to EU/PRIVATE/OTHER.

Classification logic:
- EU: Institution name contains European/EU/Council of Europe patterns, or known EU bodies
- PRIVATE: Sector = "industry" 
- OTHER: Everything else
"""
import pandas as pd
import re
from pathlib import Path

# Patterns for EU institutions
EU_PATTERNS = [
    r'european',
    r'\beu\b',
    r'council of europe',
    r'european commission',
    r'european parliament',
    r'european union',
    r'\benisa\b',
    r'\beib\b',
    r'eurofound',
    r'eurocontrol',
    r'cepej',  # European Commission for the efficiency of Justice
]

# Known EU institution names (exact or partial matches)
EU_INSTITUTIONS = {
    'European Commission',
    'European Parliament',
    'Council of the European Union',
}

def classify_institution(institution: str, sector: str) -> str:
    """Classify an institution as EU, PRIVATE, or OTHER."""
    inst_lower = str(institution).lower().strip()
    sector_lower = str(sector).lower().strip() if pd.notna(sector) else ''
    
    # Check for PRIVATE (industry sector)
    if sector_lower == 'industry':
        return 'PRIVATE'
    
    # Check for EU patterns
    for pattern in EU_PATTERNS:
        if re.search(pattern, inst_lower, re.IGNORECASE):
            return 'EU'
    
    # Default to OTHER
    return 'OTHER'

def main():
    # Load the CSV
    csv_path = Path('data/all_manifestos.csv')
    df = pd.read_csv(csv_path, encoding='utf-8')
    
    # Filter to included documents only
    df_inc = df[df['Status'].str.lower().str.strip() == 'included'].copy()
    print(f"Total included documents: {len(df_inc)}")
    
    # Get unique institutions with their sector
    inst_data = df_inc.groupby('Institution').agg({
        'Sector': 'first',
        'Country': 'first',
        'Status': 'count'  # number of documents
    }).reset_index()
    inst_data.columns = ['Institution', 'Sector', 'Country', 'doc_count']
    
    print(f"Unique institutions: {len(inst_data)}")
    
    # Classify each institution
    inst_data['group'] = inst_data.apply(
        lambda row: classify_institution(row['Institution'], row['Sector']), 
        axis=1
    )
    
    # Show summary
    print("\nClassification summary:")
    print(inst_data['group'].value_counts())
    
    # Show EU institutions
    print("\n=== EU INSTITUTIONS ===")
    eu_insts = inst_data[inst_data['group'] == 'EU']
    for _, row in eu_insts.iterrows():
        print(f"  {row['Institution']} ({row['doc_count']} docs)")
    
    # Show PRIVATE institutions
    print("\n=== PRIVATE INSTITUTIONS ===")
    priv_insts = inst_data[inst_data['group'] == 'PRIVATE']
    for _, row in priv_insts.iterrows():
        print(f"  {row['Institution']} ({row['doc_count']} docs)")
    
    # Save the mapping
    output_path = Path('data/institutions_groups.csv')
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    mapping_df = inst_data[['Institution', 'group', 'Sector', 'Country', 'doc_count']]
    mapping_df.to_csv(output_path, index=False, encoding='utf-8')
    print(f"\nSaved mapping to {output_path}")
    
    # Also print document counts by group
    df_inc_with_group = df_inc.merge(
        mapping_df[['Institution', 'group']], 
        on='Institution', 
        how='left'
    )
    print("\nDocuments per group:")
    print(df_inc_with_group['group'].value_counts())

if __name__ == '__main__':
    main()

