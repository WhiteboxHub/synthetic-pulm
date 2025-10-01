import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
import os

# Set style for better visualizations
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (15, 10)

class PhysicianDistributionAnalyzer:
    def __init__(self):
        self.state_pop_data = None
        self.physician_data = None
        self.prescription_data = None
        self.npi_data = None
        
    def load_data(self, state_file, physician_file, prescription_file, npi_file):
        """Load all four CSV files"""
        print("Loading data files...")
        
        # Load state population data
        self.state_pop_data = pd.read_csv(state_file)
        print(f"Loaded {len(self.state_pop_data)} state records")
        
        # Load physician practice data with dtype specification to avoid warnings
        self.physician_data = pd.read_csv(physician_file, low_memory=False)
        print(f"Loaded {len(self.physician_data)} physician practice records")
        
        # Load prescription data
        self.prescription_data = pd.read_csv(prescription_file)
        print(f"Loaded {len(self.prescription_data)} prescription records")
        
        # Load NPI registry data with dtype specification to avoid warnings
        self.npi_data = pd.read_csv(npi_file, low_memory=False)
        print(f"Loaded {len(self.npi_data)} NPI records")
        
        print("\nData loading complete!")
        print("\nPhysician Data Columns:", list(self.physician_data.columns)[:10], "...")
        print("NPI Data Columns:", list(self.npi_data.columns)[:10], "...")
        
    def analyze_state_distribution(self):
        """Analyze physician distribution by state"""
        print("=" * 60)
        print("STATE DISTRIBUTION ANALYSIS")
        print("=" * 60)
        
        # From physician practice data
        state_counts = self.physician_data['State'].value_counts()
        print("\nTop 10 States by Number of Practice Locations:")
        print(state_counts.head(10))
        
        # From NPI data
        npi_state_counts = self.npi_data['Provider Business Practice Location Address State Name'].value_counts()
        print("\nTop 10 States from NPI Registry:")
        print(npi_state_counts.head(10))
        
        return state_counts, npi_state_counts
    
    def analyze_specialty_distribution(self):
        """Analyze distribution by medical specialty"""
        print("\n" + "=" * 60)
        print("SPECIALTY DISTRIBUTION ANALYSIS")
        print("=" * 60)
        
        # From physician data
        primary_specialty = self.physician_data['pri_spec'].value_counts()
        print("\nTop 15 Primary Specialties:")
        print(primary_specialty.head(15))
        
        # From prescription data
        prescription_specialty = self.prescription_data['Prscrbr_Type'].value_counts()
        print("\nTop 15 Prescriber Types:")
        print(prescription_specialty.head(15))
        
        return primary_specialty, prescription_specialty
    
    def analyze_gender_distribution(self):
        """Analyze physician distribution by gender"""
        print("\n" + "=" * 60)
        print("GENDER DISTRIBUTION ANALYSIS")
        print("=" * 60)
        
        # From physician data
        gender_counts = self.physician_data['gndr'].value_counts()
        print("\nGender Distribution (Physician Data):")
        print(gender_counts)
        print(f"\nPercentages:")
        print(gender_counts / len(self.physician_data) * 100)
        
        # From NPI data
        npi_gender = self.npi_data['Provider Sex Code'].value_counts()
        print("\nGender Distribution (NPI Data):")
        print(npi_gender)
        
        return gender_counts, npi_gender
    
    def analyze_credentials(self):
        """Analyze distribution of credentials"""
        print("\n" + "=" * 60)
        print("CREDENTIALS DISTRIBUTION ANALYSIS")
        print("=" * 60)
        
        # From physician data - check if column exists
        cred_col = None
        for col in self.physician_data.columns:
            if 'cred' in col.lower():
                cred_col = col
                break
        
        if cred_col:
            cred_counts = self.physician_data[cred_col].dropna().astype(str).str.strip().value_counts()
            print(f"\nTop Credentials (from column: {cred_col}):")
            print(cred_counts.head(10))
        else:
            print("\nCredentials column not found in physician data")
            cred_counts = None
        
        # From NPI data
        if 'Provider Credential Text' in self.npi_data.columns:
            npi_cred = self.npi_data['Provider Credential Text'].dropna().value_counts()
            print("\nTop Credentials (NPI Data):")
            print(npi_cred.head(10))
        else:
            print("\nProvider Credential Text column not found in NPI data")
            npi_cred = None
        
        return cred_counts, npi_cred
    
    def analyze_organization_size(self):
        """Analyze distribution by organization size"""
        print("\n" + "=" * 60)
        print("ORGANIZATION SIZE ANALYSIS")
        print("=" * 60)
        
        # From physician data
        org_sizes = self.physician_data['num_org_mem'].dropna()
        
        print(f"\nOrganization Size Statistics:")
        print(f"Mean: {org_sizes.mean():.2f}")
        print(f"Median: {org_sizes.median():.2f}")
        print(f"Min: {org_sizes.min():.0f}")
        print(f"Max: {org_sizes.max():.0f}")
        print(f"Std Dev: {org_sizes.std():.2f}")
        
        # Create size categories
        def categorize_size(size):
            if pd.isna(size):
                return 'Unknown'
            elif size <= 5:
                return 'Solo/Small (1-5)'
            elif size <= 25:
                return 'Medium (6-25)'
            elif size <= 100:
                return 'Large (26-100)'
            else:
                return 'Very Large (100+)'
        
        self.physician_data['org_size_category'] = self.physician_data['num_org_mem'].apply(categorize_size)
        size_distribution = self.physician_data['org_size_category'].value_counts()
        print("\nOrganization Size Categories:")
        print(size_distribution)
        
        return org_sizes, size_distribution
    
    def analyze_prescription_patterns(self):
        """Analyze prescription patterns"""
        print("\n" + "=" * 60)
        print("PRESCRIPTION PATTERN ANALYSIS")
        print("=" * 60)
        
        # Top prescribed drugs
        top_drugs = self.prescription_data['Gnrc_Name'].value_counts().head(20)
        print("\nTop 20 Most Prescribed Drugs:")
        print(top_drugs)
        
        # Prescriptions by state
        state_prescriptions = self.prescription_data.groupby('Prscrbr_State_Abrvtn')['Tot_Clms'].sum().sort_values(ascending=False).head(10)
        print("\nTop 10 States by Total Claims:")
        print(state_prescriptions)
        
        return top_drugs, state_prescriptions
    
    def visualize_distributions(self):
        """Create visualization plots"""
        print("\n" + "=" * 60)
        print("GENERATING VISUALIZATIONS")
        print("=" * 60)
        
        fig, axes = plt.subplots(3, 2, figsize=(18, 15))
        fig.suptitle('Physician Distribution Analysis', fontsize=16, fontweight='bold')
        
        # 1. Top States by Physician Count
        state_counts = self.physician_data['State'].value_counts().head(15)
        axes[0, 0].barh(range(len(state_counts)), state_counts.values)
        axes[0, 0].set_yticks(range(len(state_counts)))
        axes[0, 0].set_yticklabels(state_counts.index)
        axes[0, 0].set_xlabel('Number of Practice Locations')
        axes[0, 0].set_title('Top 15 States by Practice Locations')
        axes[0, 0].invert_yaxis()
        
        # 2. Gender Distribution
        gender_data = self.physician_data['gndr'].value_counts()
        axes[0, 1].pie(gender_data.values, labels=gender_data.index, autopct='%1.1f%%', startangle=90)
        axes[0, 1].set_title('Gender Distribution')
        
        # 3. Top Specialties
        specialties = self.physician_data['pri_spec'].value_counts().head(10)
        axes[1, 0].barh(range(len(specialties)), specialties.values, color='skyblue')
        axes[1, 0].set_yticks(range(len(specialties)))
        axes[1, 0].set_yticklabels(specialties.index, fontsize=8)
        axes[1, 0].set_xlabel('Count')
        axes[1, 0].set_title('Top 10 Medical Specialties')
        axes[1, 0].invert_yaxis()
        
        # 4. Organization Size Distribution
        if 'org_size_category' in self.physician_data.columns:
            size_dist = self.physician_data['org_size_category'].value_counts()
            axes[1, 1].bar(range(len(size_dist)), size_dist.values, color='coral')
            axes[1, 1].set_xticks(range(len(size_dist)))
            axes[1, 1].set_xticklabels(size_dist.index, rotation=45, ha='right', fontsize=8)
            axes[1, 1].set_ylabel('Count')
            axes[1, 1].set_title('Organization Size Distribution')
        else:
            axes[1, 1].text(0.5, 0.5, 'Organization Size\nData Not Available', 
                           ha='center', va='center', fontsize=12)
            axes[1, 1].set_title('Organization Size Distribution')
        
        # 5. Top Prescribed Drugs
        top_drugs = self.prescription_data['Gnrc_Name'].value_counts().head(10)
        axes[2, 0].barh(range(len(top_drugs)), top_drugs.values, color='lightgreen')
        axes[2, 0].set_yticks(range(len(top_drugs)))
        axes[2, 0].set_yticklabels(top_drugs.index, fontsize=8)
        axes[2, 0].set_xlabel('Number of Prescriptions')
        axes[2, 0].set_title('Top 10 Most Prescribed Drugs')
        axes[2, 0].invert_yaxis()
        
        # 6. Credentials Distribution
        cred_col = None
        for col in self.physician_data.columns:
            if 'cred' in col.lower():
                cred_col = col
                break
        
        if cred_col:
            creds = self.physician_data[cred_col].dropna().astype(str).str.strip().value_counts().head(8)
            axes[2, 1].bar(range(len(creds)), creds.values, color='plum')
            axes[2, 1].set_xticks(range(len(creds)))
            axes[2, 1].set_xticklabels(creds.index, rotation=45, ha='right', fontsize=8)
            axes[2, 1].set_ylabel('Count')
            axes[2, 1].set_title('Top Credentials Distribution')
        else:
            axes[2, 1].text(0.5, 0.5, 'Credentials\nData Not Available', 
                           ha='center', va='center', fontsize=12)
            axes[2, 1].set_title('Credentials Distribution')
        
        plt.tight_layout()
        plt.savefig('physician_distribution_analysis.png', dpi=300, bbox_inches='tight')
        print("\nVisualization saved as 'physician_distribution_analysis.png'")
        plt.show()
    
    def generate_summary_report(self):
        """Generate a comprehensive summary report"""
        print("\n" + "=" * 60)
        print("COMPREHENSIVE SUMMARY REPORT")
        print("=" * 60)
        
        print(f"\nTotal unique physicians (NPI): {self.physician_data['NPI'].nunique()}")
        print(f"Total practice locations: {len(self.physician_data)}")
        print(f"Total states covered: {self.physician_data['State'].nunique()}")
        print(f"Total specialties: {self.physician_data['pri_spec'].nunique()}")
        print(f"Total organizations: {self.physician_data['Facility Name'].nunique()}")
        print(f"\nTotal prescription records: {len(self.prescription_data)}")
        print(f"Total unique drugs prescribed: {self.prescription_data['Gnrc_Name'].nunique()}")
        print(f"Total claims: {self.prescription_data['Tot_Clms'].sum():,.0f}")
        
        # Calculate physicians per 100k population
        state_physician_counts = self.physician_data.groupby('State')['NPI'].nunique().reset_index()
        state_physician_counts.columns = ['State', 'PhysicianCount']
        
        print("\n" + "=" * 60)
        print("Analysis complete!")
        print("=" * 60)

    def save_results(self, output_folder='analysis_results'):
        """Save all analysis results to CSV files"""
        print("\n" + "=" * 60)
        print("SAVING RESULTS TO CSV FILES")
        print("=" * 60)
        
        os.makedirs(output_folder, exist_ok=True)

        # State distribution
        state_counts, npi_state_counts = self.analyze_state_distribution()
        state_counts.reset_index().rename(columns={'index': 'State', 'count': 'Count'}).to_csv(
            os.path.join(output_folder, 'state_distribution.csv'), index=False
        )
        npi_state_counts.reset_index().rename(columns={'index': 'State', 'count': 'Count'}).to_csv(
            os.path.join(output_folder, 'npi_state_distribution.csv'), index=False
        )

        # Specialty distribution
        primary_specialty, prescription_specialty = self.analyze_specialty_distribution()
        primary_specialty.reset_index().rename(columns={'index': 'Specialty', 'count': 'Count'}).to_csv(
            os.path.join(output_folder, 'primary_specialty.csv'), index=False
        )
        prescription_specialty.reset_index().rename(columns={'index': 'Prescriber_Type', 'count': 'Count'}).to_csv(
            os.path.join(output_folder, 'prescription_specialty.csv'), index=False
        )

        # Gender distribution
        gender_counts, npi_gender = self.analyze_gender_distribution()
        gender_counts.reset_index().rename(columns={'index': 'Gender', 'count': 'Count'}).to_csv(
            os.path.join(output_folder, 'gender_distribution.csv'), index=False
        )
        npi_gender.reset_index().rename(columns={'index': 'Gender', 'count': 'Count'}).to_csv(
            os.path.join(output_folder, 'npi_gender_distribution.csv'), index=False
        )

        # Credentials
        cred_counts, npi_cred = self.analyze_credentials()
        if cred_counts is not None:
            cred_counts.reset_index().rename(columns={'index': 'Credential', 'count': 'Count'}).to_csv(
                os.path.join(output_folder, 'credentials_distribution.csv'), index=False
            )
        if npi_cred is not None:
            npi_cred.reset_index().rename(columns={'index': 'Credential', 'count': 'Count'}).to_csv(
                os.path.join(output_folder, 'npi_credentials_distribution.csv'), index=False
            )

        # Organization size
        _, size_distribution = self.analyze_organization_size()
        size_distribution.reset_index().rename(columns={'index': 'Org_Size_Category', 'count': 'Count'}).to_csv(
            os.path.join(output_folder, 'organization_size_distribution.csv'), index=False
        )

        # Prescription patterns
        top_drugs, state_prescriptions = self.analyze_prescription_patterns()
        top_drugs.reset_index().rename(columns={'index': 'Drug', 'count': 'Count'}).to_csv(
            os.path.join(output_folder, 'top_drugs.csv'), index=False
        )
        state_prescriptions.reset_index().rename(columns={'Prscrbr_State_Abrvtn': 'State', 'Tot_Clms': 'Total_Claims'}).to_csv(
            os.path.join(output_folder, 'state_prescription_claims.csv'), index=False
        )

        print(f"\n✓ All analysis results saved in folder: {output_folder}")
        print(f"✓ Total files saved: 11 CSV files")


# Usage example
if __name__ == "__main__":
    analyzer = PhysicianDistributionAnalyzer()
    
    # Load the data files
    analyzer.load_data(
        state_file='data\AHRFDashboard.csv',
        physician_file='data\Cms_physican_data.csv',
        prescription_file='data\medicare_partd.csv',
        npi_file='data\nppes_extract.csv'
    )
    
    # Run all analyses
    analyzer.analyze_state_distribution()
    analyzer.analyze_specialty_distribution()
    analyzer.analyze_gender_distribution()
    analyzer.analyze_credentials()
    analyzer.analyze_organization_size()
    analyzer.analyze_prescription_patterns()
    
    # Generate visualizations
    analyzer.visualize_distributions()
    
    # Generate summary report
    analyzer.generate_summary_report()
    
    # Save all results to CSV
    analyzer.save_results()