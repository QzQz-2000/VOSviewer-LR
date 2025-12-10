import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
import numpy as np
import re
from wordcloud import WordCloud
import warnings
import os
from difflib import SequenceMatcher
from collections import defaultdict
warnings.filterwarnings('ignore')

# Set font for display
plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'SimHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False

class ScopusAnalyzer:
    """Scopus Literature Data Analysis Class"""
    
    def __init__(self, csv_file):
        """Initialize and read CSV file"""
        self.df = pd.read_csv(csv_file, encoding='utf-8-sig')
        print(f"Successfully loaded data: {len(self.df)} literature records")
        print(f"\nData columns: {list(self.df.columns)}")

        # Create outputs directory
        if not os.path.exists('outputs'):
            os.makedirs('outputs')
            print("Created outputs directory")
        
    def basic_statistics(self):
        """Basic statistical analysis"""
        print("\n" + "="*50)
        print("Basic Statistics")
        print("="*50)
        
        print(f"\nTotal number of publications: {len(self.df)}")
        print(f"Year range: {self.df['Year'].min()} - {self.df['Year'].max()}")
        print(f"Total citations: {self.df['Cited by'].sum()}")
        print(f"Average citations: {self.df['Cited by'].mean():.2f}")
        
        # Open Access statistics
        if 'Open Access' in self.df.columns:
            oa_count = self.df['Open Access'].value_counts()
            print(f"\nOpen Access distribution:")
            print(oa_count)
        
        # Document type statistics
        if 'Document Type' in self.df.columns:
            doc_type = self.df['Document Type'].value_counts()
            print(f"\nDocument type distribution:")
            print(doc_type)
    
    def yearly_trend(self):
        """Annual publication trend analysis"""
        yearly_count = self.df.groupby('Year').size().reset_index(name='Count')
        yearly_citations = self.df.groupby('Year')['Cited by'].sum().reset_index(name='Citations')

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))

        # Publication count trend - bar chart
        ax1.bar(yearly_count['Year'], yearly_count['Count'], color='steelblue', edgecolor='black', alpha=0.7)
        ax1.set_xlabel('Year', fontsize=12)
        ax1.set_ylabel('Number of Publications', fontsize=12)
        ax1.set_title('Publication Trend Over Years', fontsize=14, fontweight='bold')
        ax1.grid(True, alpha=0.3, axis='y')
        # Ensure x-axis only shows integer years
        ax1.set_xticks(yearly_count['Year'])
        ax1.set_xticklabels([int(year) for year in yearly_count['Year']], rotation=45)

        # Citation trend - bar chart
        ax2.bar(yearly_citations['Year'], yearly_citations['Citations'],
                color='orange', edgecolor='black', alpha=0.7)
        ax2.set_xlabel('Year', fontsize=12)
        ax2.set_ylabel('Total Citations', fontsize=12)
        ax2.set_title('Citation Trend Over Years', fontsize=14, fontweight='bold')
        ax2.grid(True, alpha=0.3, axis='y')
        # Ensure x-axis only shows integer years
        ax2.set_xticks(yearly_citations['Year'])
        ax2.set_xticklabels([int(year) for year in yearly_citations['Year']], rotation=45)

        plt.tight_layout()
        plt.savefig('outputs/yearly_trend.png', dpi=300, bbox_inches='tight')
        print("\nYearly trend chart saved")

        return yearly_count, yearly_citations
    
    def top_cited_papers(self, n=10):
        """Top cited papers analysis"""
        top_papers = self.df.nlargest(n, 'Cited by')[['Title', 'Year', 'Cited by', 'Authors', 'Source title']]
        
        print(f"\n" + "="*50)
        print(f"Top {n} Highly Cited Papers")
        print("="*50)
        for idx, row in top_papers.iterrows():
            print(f"\n{row['Cited by']} citations ({row['Year']})")
            print(f"Title: {row['Title'][:100]}...")
            print(f"Authors: {row['Authors'][:80]}...")
            print(f"Source: {row['Source title']}")
        
        return top_papers
    
    def keyword_analysis(self):
        """Keyword analysis - using Index Keywords only"""
        all_keywords = []

        # Use Index Keywords only
        if 'Index Keywords' in self.df.columns:
            keywords = self.df['Index Keywords'].dropna()
            for kw_list in keywords:
                if pd.notna(kw_list):
                    kws = [k.strip().lower() for k in str(kw_list).split(';')]
                    all_keywords.extend(kws)
        else:
            print("Warning: 'Index Keywords' column not found")
            return Counter()

        # Count keyword frequency
        keyword_counts = Counter(all_keywords)
        top_keywords = keyword_counts.most_common(30)

        print(f"\n" + "="*50)
        print("Top 30 High-Frequency Keywords (Index Keywords)")
        print("="*50)
        for kw, count in top_keywords:
            print(f"{kw}: {count}")

        # Plot keyword bar chart
        if top_keywords:
            keywords, counts = zip(*top_keywords[:20])

            plt.figure(figsize=(12, 8))
            plt.barh(range(len(keywords)), counts, color='steelblue')
            plt.yticks(range(len(keywords)), keywords)
            plt.xlabel('Frequency', fontsize=12)
            plt.title('Top 20 Index Keywords Frequency', fontsize=14, fontweight='bold')
            plt.gca().invert_yaxis()
            plt.tight_layout()
            plt.savefig('outputs/top_keywords.png', dpi=300, bbox_inches='tight')
            print("\nKeyword analysis chart saved")

        return keyword_counts
    
    def journal_analysis(self, n=15):
        """Journal/source analysis"""
        journal_counts = self.df['Source title'].value_counts().head(n)
        
        print(f"\n" + "="*50)
        print(f"Top {n} Publication Journals/Conferences")
        print("="*50)
        print(journal_counts)
        
        # Plot journal distribution chart
        plt.figure(figsize=(12, 8))
        journal_counts.plot(kind='barh', color='coral')
        plt.xlabel('Number of Publications', fontsize=12)
        plt.title(f'Top {n} Publication Sources', fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.savefig('outputs/top_journals.png', dpi=300, bbox_inches='tight')
        print("\nJournal analysis chart saved")
        
        return journal_counts
    
    def author_analysis(self, n=15):
        """Author analysis"""
        all_authors = []
        for authors in self.df['Authors'].dropna():
            author_list = [a.strip() for a in str(authors).split(',')]
            all_authors.extend(author_list)
        
        author_counts = Counter(all_authors).most_common(n)
        
        print(f"\n" + "="*50)
        print(f"Top {n} Productive Authors")
        print("="*50)
        for author, count in author_counts:
            print(f"{author}: {count} publications")
        
        # Plot author distribution chart
        if author_counts:
            authors, counts = zip(*author_counts)
            
            plt.figure(figsize=(12, 8))
            plt.barh(range(len(authors)), counts, color='mediumseagreen')
            plt.yticks(range(len(authors)), authors)
            plt.xlabel('Number of Publications', fontsize=12)
            plt.title(f'Top {n} Productive Authors', fontsize=14, fontweight='bold')
            plt.gca().invert_yaxis()
            plt.tight_layout()
            plt.savefig('outputs/top_authors.png', dpi=300, bbox_inches='tight')
            print("\nAuthor analysis chart saved")
        
        return author_counts
    
    def citation_distribution(self):
        """Citation distribution analysis"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
        
        # Citation count histogram
        ax1.hist(self.df['Cited by'], bins=50, color='skyblue', edgecolor='black')
        ax1.set_xlabel('Citations', fontsize=12)
        ax1.set_ylabel('Number of Papers', fontsize=12)
        ax1.set_title('Citation Distribution', fontsize=14, fontweight='bold')
        ax1.grid(True, alpha=0.3)
        
        # Citation box plot (by year)
        yearly_citations = [self.df[self.df['Year'] == year]['Cited by'].values 
                           for year in sorted(self.df['Year'].unique())]
        ax2.boxplot(yearly_citations, labels=sorted(self.df['Year'].unique()))
        ax2.set_xlabel('Year', fontsize=12)
        ax2.set_ylabel('Citations', fontsize=12)
        ax2.set_title('Citation Distribution by Year', fontsize=14, fontweight='bold')
        ax2.tick_params(axis='x', rotation=45)
        ax2.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig('outputs/citation_distribution.png', dpi=300, bbox_inches='tight')
        print("\nCitation distribution chart saved")
    
    def growth_rate_analysis(self):
        """Growth rate analysis"""
        yearly_count = self.df.groupby('Year').size().reset_index(name='Count')
        yearly_count['Growth_Rate'] = yearly_count['Count'].pct_change() * 100
        
        print(f"\n" + "="*50)
        print("Annual Growth Rate Analysis")
        print("="*50)
        print(yearly_count[['Year', 'Count', 'Growth_Rate']])
        
        # Calculate Compound Annual Growth Rate (CAGR)
        if len(yearly_count) > 1:
            first_year = yearly_count.iloc[0]
            last_year = yearly_count.iloc[-1]
            years = last_year['Year'] - first_year['Year']
            if years > 0:
                cagr = (((last_year['Count'] / first_year['Count']) ** (1/years)) - 1) * 100
                print(f"\nCompound Annual Growth Rate (CAGR): {cagr:.2f}%")
        
        return yearly_count

    def create_thesaurus(self, similarity_threshold=0.85, min_frequency=2):
        """
        Identify synonyms in Author Keywords and generate Thesaurus file

        Parameters:
            similarity_threshold: Similarity threshold (0-1), default 0.85
            min_frequency: Minimum occurrence frequency, default 2
        """
        print(f"\n" + "="*50)
        print("Author Keywords Synonym Identification and Thesaurus Generation")
        print("="*50)

        # Extract all Author Keywords
        all_keywords = []
        keyword_original_forms = defaultdict(list)  # Store original forms of each normalized word

        if 'Author Keywords' in self.df.columns:
            keywords = self.df['Author Keywords'].dropna()
            for kw_list in keywords:
                if pd.notna(kw_list):
                    kws = [k.strip() for k in str(kw_list).split(';')]
                    all_keywords.extend(kws)
        else:
            print("Warning: 'Author Keywords' column not found")
            return

        # Count keyword frequency
        keyword_counts = Counter(all_keywords)

        # Filter low-frequency words
        filtered_keywords = {kw: count for kw, count in keyword_counts.items()
                            if count >= min_frequency and kw.strip() != ''}

        print(f"\nTotal keywords: {len(all_keywords)}")
        print(f"Unique keywords: {len(keyword_counts)}")
        print(f"After filtering (frequency>={min_frequency}): {len(filtered_keywords)}")

        # Keyword grouping (based on normalization)
        def normalize_keyword(kw):
            """Normalize keyword"""
            # Convert to lowercase, remove extra spaces
            normalized = kw.lower().strip()
            # Remove differences in hyphens and underscores
            normalized = normalized.replace('-', ' ').replace('_', ' ')
            # Remove extra spaces
            normalized = ' '.join(normalized.split())
            return normalized

        # Group keywords by normalized form
        for kw in filtered_keywords.keys():
            normalized = normalize_keyword(kw)
            keyword_original_forms[normalized].append(kw)

        # Similarity detection function
        def similarity(s1, s2):
            """Calculate similarity between two strings"""
            return SequenceMatcher(None, s1, s2).ratio()

        # Detect singular/plural relationship
        def is_plural_variant(word1, word2):
            """Detect if words are singular/plural variants"""
            if word1 + 's' == word2 or word1 + 'es' == word2:
                return True
            if word2 + 's' == word1 or word2 + 'es' == word1:
                return True
            if word1.endswith('ies') and word1[:-3] + 'y' == word2:
                return True
            if word2.endswith('ies') and word2[:-3] + 'y' == word1:
                return True
            return False

        # Build synonym groups
        synonym_groups = []
        processed = set()

        normalized_keywords = list(keyword_original_forms.keys())

        for i, kw1 in enumerate(normalized_keywords):
            if kw1 in processed:
                continue

            group = set(keyword_original_forms[kw1])
            processed.add(kw1)

            # Find similar keywords
            for j, kw2 in enumerate(normalized_keywords[i+1:], i+1):
                if kw2 in processed:
                    continue

                # Check if singular/plural or highly similar
                sim = similarity(kw1, kw2)
                if is_plural_variant(kw1, kw2) or sim >= similarity_threshold:
                    group.update(keyword_original_forms[kw2])
                    processed.add(kw2)

            if len(group) > 1:  # Only keep groups with synonyms
                # Select the most common form as the standard form
                sorted_group = sorted(group, key=lambda x: filtered_keywords[x], reverse=True)
                synonym_groups.append(sorted_group)

        # Generate Thesaurus file
        thesaurus_file = 'outputs/thesaurus.txt'
        with open(thesaurus_file, 'w', encoding='utf-8') as f:
            f.write("# Author Keywords Thesaurus File\n")
            f.write("# Format: standard_term;synonym1;synonym2;...\n")
            f.write(f"# Similarity threshold: {similarity_threshold}\n")
            f.write(f"# Minimum frequency: {min_frequency}\n")
            f.write("#" + "="*70 + "\n\n")

            for group in sorted(synonym_groups, key=lambda x: filtered_keywords[x[0]], reverse=True):
                # First word is the standard term (highest frequency)
                standard_term = group[0]
                frequency = filtered_keywords[standard_term]

                # Write synonym group
                f.write(f"{';'.join(group)}\n")
                f.write(f"# Standard term: {standard_term} (frequency: {frequency})\n\n")

        print(f"\nIdentified {len(synonym_groups)} synonym groups")
        print(f"Thesaurus file saved to: {thesaurus_file}")

        # Display top 10 synonym groups
        print(f"\nTop 10 synonym group examples:")
        print("-"*70)
        for idx, group in enumerate(synonym_groups[:10], 1):
            standard_term = group[0]
            frequency = sum(filtered_keywords[kw] for kw in group)
            print(f"\n{idx}. Standard term: {standard_term}")
            print(f"   Synonym group: {group}")
            print(f"   Total frequency: {frequency}")

        # Generate statistical report
        report_file = 'outputs/thesaurus_report.txt'
        with open(report_file, 'w', encoding='utf-8') as f:
            f.write("Author Keywords Thesaurus Statistical Report\n")
            f.write("="*70 + "\n\n")
            f.write(f"Analysis parameters:\n")
            f.write(f"  - Similarity threshold: {similarity_threshold}\n")
            f.write(f"  - Minimum frequency: {min_frequency}\n\n")
            f.write(f"Statistical results:\n")
            f.write(f"  - Total keywords: {len(all_keywords)}\n")
            f.write(f"  - Unique keywords: {len(keyword_counts)}\n")
            f.write(f"  - Keywords after filtering: {len(filtered_keywords)}\n")
            f.write(f"  - Synonym groups identified: {len(synonym_groups)}\n\n")
            f.write("="*70 + "\n\n")

            f.write("Detailed synonym list:\n\n")
            for idx, group in enumerate(synonym_groups, 1):
                standard_term = group[0]
                frequency = sum(filtered_keywords[kw] for kw in group)
                f.write(f"{idx}. Standard term: {standard_term}\n")
                f.write(f"   Synonym group: {', '.join(group)}\n")
                f.write(f"   Total frequency: {frequency}\n")
                f.write(f"   Individual frequencies: {', '.join([f'{kw}({filtered_keywords[kw]})' for kw in group])}\n\n")

        print(f"\nDetailed report saved to: {report_file}")

        # Generate VOSviewer compatible Thesaurus file
        self._generate_vosviewer_thesaurus(synonym_groups, filtered_keywords)

        return synonym_groups

    def _generate_vosviewer_thesaurus(self, synonym_groups, keyword_counts):
        """
        Generate VOSviewer compatible format Thesaurus file

        VOSviewer format requirements:
        - Two-column format: label (original word) and replace_by (standard term)
        - Tab-separated TXT file
        - First row is header
        """
        vosviewer_txt = 'outputs/thesaurus_vosviewer.txt'
        vosviewer_csv = 'outputs/thesaurus_vosviewer.csv'

        # Generate TXT format (Tab-separated)
        with open(vosviewer_txt, 'w', encoding='utf-8') as f:
            # Write header
            f.write("label\treplace_by\n")

            # Write each synonym group
            for group in sorted(synonym_groups, key=lambda x: keyword_counts.get(x[0], 0), reverse=True):
                if len(group) > 1:
                    # First is the standard term (replace_by)
                    standard_term = group[0]

                    # Others are words to be replaced (label)
                    for synonym in group[1:]:
                        f.write(f"{synonym}\t{standard_term}\n")

        # Generate CSV format
        with open(vosviewer_csv, 'w', encoding='utf-8') as f:
            # Write header
            f.write("label,replace_by\n")

            # Write each synonym group
            for group in sorted(synonym_groups, key=lambda x: keyword_counts.get(x[0], 0), reverse=True):
                if len(group) > 1:
                    # First is the standard term (replace_by)
                    standard_term = group[0]

                    # Others are words to be replaced (label)
                    for synonym in group[1:]:
                        # If contains comma, need to wrap in quotes
                        label_escaped = f'"{synonym}"' if ',' in synonym else synonym
                        standard_escaped = f'"{standard_term}"' if ',' in standard_term else standard_term
                        f.write(f"{label_escaped},{standard_escaped}\n")

        print(f"\nVOSviewer compatible formats saved:")
        print(f"  - TXT format (Tab-separated): {vosviewer_txt}")
        print(f"  - CSV format: {vosviewer_csv}")
        print("\nUsage instructions:")
        print("  1. Open Create Map in VOSviewer")
        print("  2. After selecting data source, click 'Thesaurus file' button")
        print("  3. Select thesaurus_vosviewer.txt or thesaurus_vosviewer.csv")
        print("  4. VOSviewer will automatically unify variant words to standard terms")

    def generate_report(self):
        """Generate complete analysis report"""
        print("\n" + "="*70)
        print("Scopus Literature Data Complete Analysis Report")
        print("="*70)
        
        # 1. Basic statistics
        self.basic_statistics()
        
        # 2. Yearly trend
        self.yearly_trend()
        
        # 3. Growth rate analysis
        self.growth_rate_analysis()
        
        # 4. Top cited papers
        self.top_cited_papers()
        
        # 5. Keyword analysis
        self.keyword_analysis()
        
        # 6. Journal analysis
        self.journal_analysis()
        
        # 7. Author analysis
        self.author_analysis()
        
        # 8. Citation distribution
        self.citation_distribution()
        
        print("\n" + "="*70)
        print("Analysis complete! All charts saved to outputs directory")
        print("="*70)


def main():
    """Main function"""
    print("Scopus Literature Data Analysis Tool")
    print("="*70)
    
    # Replace with your CSV file path
    csv_file = "export.csv"  # Modify this
    
    # Create analyzer instance
    analyzer = ScopusAnalyzer(csv_file)

    # Generate complete report
    analyzer.generate_report()

    # Generate Author Keywords Thesaurus file
    print("\n" + "="*70)
    analyzer.create_thesaurus(similarity_threshold=0.85, min_frequency=2)


if __name__ == "__main__":
    # Usage example
    print("""
Usage:
1. Place your Scopus CSV file in the same directory
2. Modify the csv_file variable in the code to your filename
3. Run the script: python scopus_analysis.py

Available analyses include:
- Annual publication trends
- Citation trend analysis
- Top cited papers identification
- Keyword hotspot analysis
- Journal/conference distribution
- Productive author identification
- Citation distribution statistics
- Growth rate analysis
- Author Keywords synonym identification and Thesaurus generation

Output files:
- outputs/yearly_trend.png - Yearly trend chart
- outputs/top_keywords.png - High-frequency keywords chart
- outputs/top_journals.png - Journal distribution chart
- outputs/top_authors.png - Author distribution chart
- outputs/citation_distribution.png - Citation distribution chart
- outputs/thesaurus.txt - Author Keywords thesaurus (general format)
- outputs/thesaurus_vosviewer.txt - VOSviewer Thesaurus (Tab-separated)
- outputs/thesaurus_vosviewer.csv - VOSviewer Thesaurus (CSV format)
- outputs/thesaurus_report.txt - Detailed synonym identification report

VOSviewer usage:
1. Create Map in VOSviewer
2. After selecting data source, click 'Thesaurus file' button
3. Select thesaurus_vosviewer.txt or thesaurus_vosviewer.csv
4. VOSviewer will automatically unify variant words to standard terms
""")
    main()

    # If you want to run a specific analysis separately, you can do:
    # analyzer = ScopusAnalyzer("your_file.csv")
    # analyzer.yearly_trend()
    # analyzer.keyword_analysis()
    # analyzer.create_thesaurus(similarity_threshold=0.85, min_frequency=2)