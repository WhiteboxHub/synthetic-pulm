import pandas as pd
import numpy as np
import random
from faker import Faker

fake = Faker()
np.random.seed(42)
random.seed(42)

class PulmonaryPersonaGenerator:
    def __init__(self):
        self.credentials_df = None
        self.gender_df = None
        self.npi_credentials_df = None
        self.npi_gender_df = None
        self.npi_state_df = None
        self.org_size_df = None
        self.prescription_specialty_df = None
        self.primary_specialty_df = None
        self.state_df = None
        self.state_prescription_df = None
        self.top_drugs_df = None
        
    def load_csv_files(self, folder_path='analysis_results'):
        """Load all CSV files from the analysis results"""
        print("Loading CSV files...")
        
        try:
            self.credentials_df = pd.read_csv(f'{folder_path}/credentials_distribution.csv')
            self.gender_df = pd.read_csv(f'{folder_path}/gender_distribution.csv')
            self.npi_credentials_df = pd.read_csv(f'{folder_path}/npi_credentials_distribution.csv')
            self.npi_gender_df = pd.read_csv(f'{folder_path}/npi_gender_distribution.csv')
            self.npi_state_df = pd.read_csv(f'{folder_path}/npi_state_distribution.csv')
            self.org_size_df = pd.read_csv(f'{folder_path}/organization_size_distribution.csv')
            self.prescription_specialty_df = pd.read_csv(f'{folder_path}/prescription_specialty.csv')
            self.primary_specialty_df = pd.read_csv(f'{folder_path}/primary_specialty.csv')
            self.state_df = pd.read_csv(f'{folder_path}/state_distribution.csv')
            self.state_prescription_df = pd.read_csv(f'{folder_path}/state_prescription_claims.csv')
            self.top_drugs_df = pd.read_csv(f'{folder_path}/top_drugs.csv')
            
            print("✓ All CSV files loaded successfully!")
            
        except FileNotFoundError as e:
            print(f"Error: Could not find CSV file - {e}")
            print("Please ensure all CSV files are in the 'analysis_results' folder")
            raise
    
    def prepare_distributions(self):
        """Prepare probability distributions from loaded data"""
        print("Preparing distributions...")
        
        # Gender distribution (using NPI data)
        gender_total = self.npi_gender_df['Count'].sum()
        self.gender_dist = dict(zip(
            self.npi_gender_df['Gender'],
            self.npi_gender_df['Count'] / gender_total
        ))
        
        # Credential distribution (top credentials only)
        cred_df = self.credentials_df.head(10)
        cred_total = cred_df['Count'].sum()
        self.credential_dist = dict(zip(
            cred_df['Credential'],
            cred_df['Count'] / cred_total
        ))
        
        # State distribution (top 20 states)
        state_df = self.npi_state_df.head(20)
        state_total = state_df['Count'].sum()
        self.state_dist = dict(zip(
            state_df['State'],
            state_df['Count'] / state_total
        ))
        
        # Organization size distribution
        org_total = self.org_size_df['Count'].sum()
        self.org_size_dist = dict(zip(
            self.org_size_df['Org_Size_Category'],
            self.org_size_df['Count'] / org_total
        ))
        
        # Top drugs for pulmonary (filter relevant ones)
        self.pulmonary_drugs = self.top_drugs_df['Drug'].head(15).tolist()
        
        print("✓ Distributions prepared!")
        
    def generate_npi(self):
        """Generate a realistic 10-digit NPI"""
        return str(random.randint(1000000000, 9999999999))
    
    def select_credential(self):
        """Select credential based on actual distribution"""
        credentials = list(self.credential_dist.keys())
        probabilities = list(self.credential_dist.values())
        return np.random.choice(credentials, p=probabilities)
    
    def select_gender(self):
        """Select gender based on actual distribution"""
        genders = list(self.gender_dist.keys())
        probabilities = list(self.gender_dist.values())
        return np.random.choice(genders, p=probabilities)
    
    def select_state(self):
        """Select state based on weighted distribution"""
        states = list(self.state_dist.keys())
        probabilities = list(self.state_dist.values())
        return np.random.choice(states, p=probabilities)
    
    def select_org_size(self):
        """Select organization size based on actual distribution"""
        sizes = list(self.org_size_dist.keys())
        probabilities = list(self.org_size_dist.values())
        return np.random.choice(sizes, p=probabilities)
    
    def generate_years_experience(self):
        """Generate years of experience (skewed toward experienced physicians)"""
        return max(0, int(np.random.gamma(shape=3, scale=5)))
    
    def generate_patient_volume(self, org_size):
        """Generate monthly patient volume based on org size"""
        if 'Solo/Small' in org_size:
            return random.randint(40, 80)
        elif 'Medium' in org_size:
            return random.randint(70, 120)
        elif 'Large' in org_size:
            return random.randint(100, 180)
        else:  # Very Large
            return random.randint(150, 250)
    
    def generate_prescription_patterns(self):
        """Generate prescription patterns from actual top drugs"""
        num_drugs = random.randint(5, 9)
        return random.sample(self.pulmonary_drugs, min(num_drugs, len(self.pulmonary_drugs)))
    
    def generate_persona(self, persona_id):
        """Generate a complete pulmonary physician persona"""
        gender = self.select_gender()
        credential = self.select_credential()
        state = self.select_state()
        org_size = self.select_org_size()
        years_exp = self.generate_years_experience()
        
        # Generate name based on gender
        if gender == 'M':
            first_name = fake.first_name_male()
        elif gender == 'F':
            first_name = fake.first_name_female()
        else:
            first_name = fake.first_name()
        last_name = fake.last_name()
        
        # Calculate age based on experience
        age = 28 + years_exp + random.randint(0, 5)
        
        # Pulmonary subspecialties
        subspecialties = [
            'General Pulmonary', 'Critical Care', 'Sleep Medicine',
            'Interventional Pulmonology', 'Pulmonary Hypertension',
            'Interstitial Lung Disease', 'Asthma/COPD Specialist'
        ]
        
        practice_settings = [
            'Hospital-based', 'Private Practice', 'Academic Medical Center',
            'Multi-specialty Group', 'Pulmonary-only Practice'
        ]
        
        persona = {
            'Persona_ID': f'PULM_{persona_id:03d}',
            'NPI': self.generate_npi(),
            'First_Name': first_name,
            'Last_Name': last_name,
            'Credential': credential,
            'Gender': gender,
            'Age': age,
            'Years_Experience': years_exp,
            'State': state,
            'City': fake.city(),
            'Specialty': 'Pulmonary Disease',
            'Subspecialty': random.choice(subspecialties),
            'Practice_Setting': random.choice(practice_settings),
            'Organization_Size': org_size,
            'Monthly_Patient_Volume': self.generate_patient_volume(org_size),
            'Accepts_Medicare': random.choice([True, True, True, False]),
            'Board_Certified': random.choice([True, True, True, True, False]),
            'Telemedicine_Provider': random.choice([True, False]),
            'Top_Prescribed_Drugs': ', '.join(self.generate_prescription_patterns()),
            'EMR_System': random.choice(['Epic', 'Cerner', 'Allscripts', 'Meditech', 'Other']),
            'Research_Active': random.choice([True, False]) if years_exp > 5 else False,
        }
        
        return persona
    
    def generate_personas(self, num_personas=20):
        """Generate multiple personas"""
        personas = []
        for i in range(1, num_personas + 1):
            personas.append(self.generate_persona(i))
        return pd.DataFrame(personas)
    
    def save_to_csv(self, df, filename='pulmonary_synthetic_personas.csv'):
        """Save personas to CSV"""
        df.to_csv(filename, index=False)
        print(f"\n✓ Generated {len(df)} pulmonary physician personas")
        print(f"✓ Saved to: {filename}")
        return filename

# Main execution
if __name__ == "__main__":
    print("="*60)
    print("PULMONARY PHYSICIAN PERSONA GENERATOR")
    print("="*60)
    
    generator = PulmonaryPersonaGenerator()
    
    # Load all CSV files
    generator.load_csv_files(folder_path='analysis_results')
    
    # Prepare distributions
    generator.prepare_distributions()
    
    # Generate 20 pulmonary physician personas
    print("\nGenerating personas...")
    personas_df = generator.generate_personas(num_personas=20)
    
    # Save to CSV
    generator.save_to_csv(personas_df)
    
    # Display summary statistics
    print("\n" + "="*60)
    print("PERSONA GENERATION SUMMARY")
    print("="*60)
    
    print(f"\nTotal Personas Generated: {len(personas_df)}")
    
    print(f"\nGender Distribution:")
    print(personas_df['Gender'].value_counts())
    print(f"Percentages: {personas_df['Gender'].value_counts(normalize=True).mul(100).round(1)}%")
    
    print(f"\nCredential Distribution:")
    print(personas_df['Credential'].value_counts())
    
    print(f"\nState Distribution (Top 5):")
    print(personas_df['State'].value_counts().head())
    
    print(f"\nOrganization Size Distribution:")
    print(personas_df['Organization_Size'].value_counts())
    
    print(f"\nSubspecialty Distribution:")
    print(personas_df['Subspecialty'].value_counts())
    
    print(f"\nPractice Setting Distribution:")
    print(personas_df['Practice_Setting'].value_counts())
    
    print(f"\nStatistics:")
    print(f"  Average Years of Experience: {personas_df['Years_Experience'].mean():.1f}")
    print(f"  Average Age: {personas_df['Age'].mean():.1f}")
    print(f"  Average Monthly Patient Volume: {personas_df['Monthly_Patient_Volume'].mean():.0f}")
    print(f"  Board Certified: {personas_df['Board_Certified'].sum()} / {len(personas_df)}")
    print(f"  Telemedicine Providers: {personas_df['Telemedicine_Provider'].sum()} / {len(personas_df)}")
    
    # Display first 3 personas as sample
    print("\n" + "="*60)
    print("SAMPLE PERSONAS (First 3)")
    print("="*60)
    pd.set_option('display.max_columns', None)
    pd.set_option('display.width', None)
    print(personas_df.head(3).to_string(index=False))
    
    print("\n" + "="*60)
    print("✓ Persona generation complete!")
    print("="*60)