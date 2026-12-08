"""
Similarity Analyzer Module

Handles the computation of semantic similarity between job descriptions
and resumes using cosine similarity on embeddings.
"""

import logging
from typing import List, Dict, Any, Tuple
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import pandas as pd

from .embedding_model import EmbeddingModel
from .document_processor import DocumentProcessor


class SimilarityAnalyzer:
    """
    Analyzes semantic similarity between job descriptions and resumes.
    """
    
    def __init__(self, embedding_model: EmbeddingModel, document_processor: DocumentProcessor):
        """
        Initialize the similarity analyzer.
        
        Args:
            embedding_model (EmbeddingModel): Pre-initialized embedding model
            document_processor (DocumentProcessor): Pre-initialized document processor
        """
        self.embedding_model = embedding_model
        self.document_processor = document_processor
    
    def analyze_resumes(self, job_description: str, resume_files: List[str], batch_size: int = 32) -> pd.DataFrame:
        """
        Analyze and rank resumes based on similarity to job description.
        
        Args:
            job_description (str): Job description text
            resume_files (List[str]): List of resume file paths
            batch_size (int): Batch size for embedding generation
            
        Returns:
            pd.DataFrame: DataFrame with ranked results
        """
        try:
            # Process job description
            job_desc_processed = self.embedding_model.preprocess_text(job_description)
            job_desc_embedding = self.embedding_model.generate_single_embedding(job_desc_processed)
            jd_keywords = self.document_processor.extract_keywords(job_description, top_n=15)
            
            # Process resumes
            resume_data = []
            resume_texts = []
            
            for file_path in resume_files:
                try:
                    # Extract text from resume
                    doc_data = self.document_processor.extract_text(file_path)
                    
                    # Preprocess text
                    processed_text = self.embedding_model.preprocess_text(doc_data['cleaned_text'])
                    
                    resume_data.append({
                        'file_path': file_path,
                        'file_name': doc_data['file_name'],
                        'raw_text': doc_data['raw_text'],
                        'cleaned_text': doc_data['cleaned_text'],
                        'processed_text': processed_text,
                        'metadata': doc_data['metadata'],
                        'word_count': doc_data['word_count'],
                        'char_count': doc_data['char_count']
                    })
                    
                    resume_texts.append(processed_text)
                    
                except Exception as e:
                    logging.error(f"Error processing resume {file_path}: {str(e)}")
                    continue
            
            if not resume_texts:
                raise ValueError("No valid resumes could be processed")
            
            # Generate embeddings for all resumes
            resume_embeddings = self.embedding_model.generate_embeddings(resume_texts, batch_size=batch_size)
            
            # Calculate similarities
            similarities = cosine_similarity([job_desc_embedding], resume_embeddings)[0]
            
            # Create results
            results = []
            for i, resume_info in enumerate(resume_data):
                # Extract keywords from full cleaned resume text
                keywords = self.document_processor.extract_keywords(
                    resume_info['cleaned_text'], top_n=10
                )
                resume_text_lower = resume_info['cleaned_text'].lower()
                matched_keywords = [kw for kw in jd_keywords if kw in resume_text_lower]
                missing_keywords = [kw for kw in jd_keywords if kw not in resume_text_lower]
                
                # Calculate additional metrics
                similarity_score = float(similarities[i])
                confidence_level = self._calculate_confidence_level(similarity_score)
                
                results.append({
                    'rank': 0,  # Will be set after sorting
                    'file_name': resume_info['file_name'],
                    'similarity_score': similarity_score,
                    'confidence_level': confidence_level,
                    'keywords': ', '.join(keywords),
                    'matched_keywords': ', '.join(matched_keywords),
                    'missing_keywords': ', '.join(missing_keywords),
                    'word_count': resume_info['word_count'],
                    'char_count': resume_info['char_count'],
                    'sections_found': ', '.join(resume_info['metadata']['sections_found']),
                    'email_addresses': ', '.join(resume_info['metadata']['email_addresses']),
                    'urls': ', '.join(resume_info['metadata']['urls']),
                    'preview_text': resume_info['raw_text'][:2000],
                    'file_path': resume_info['file_path']
                })
            
            # Sort by similarity score (descending)
            results.sort(key=lambda x: x['similarity_score'], reverse=True)
            
            # Add ranks
            for i, result in enumerate(results):
                result['rank'] = i + 1
            
            # Convert to DataFrame
            df = pd.DataFrame(results)
            
            # Reorder columns for better display
            column_order = [
                'rank', 'file_name', 'similarity_score', 'confidence_level',
                'keywords', 'matched_keywords', 'missing_keywords',
                'word_count', 'sections_found', 'email_addresses', 'urls', 'preview_text'
            ]
            
            # Only include columns that exist
            existing_columns = [col for col in column_order if col in df.columns]
            df = df[existing_columns]
            
            # Ensure we return a DataFrame, not a Series
            if isinstance(df, pd.Series):
                df = df.to_frame().T
            
            return df
            
        except Exception as e:
            logging.error(f"Error in resume analysis: {str(e)}")
            raise
    
    def _calculate_confidence_level(self, similarity_score: float) -> str:
        """
        Calculate confidence level based on similarity score.
        
        Args:
            similarity_score (float): Similarity score between 0 and 1
            
        Returns:
            str: Confidence level description
        """
        if similarity_score >= 0.8:
            return "Excellent Match"
        elif similarity_score >= 0.6:
            return "Good Match"
        elif similarity_score >= 0.4:
            return "Moderate Match"
        elif similarity_score >= 0.2:
            return "Weak Match"
        else:
            return "Poor Match"
    
    def get_analysis_summary(self, results_df: pd.DataFrame) -> Dict[str, Any]:
        """
        Generate a summary of the analysis results.
        
        Args:
            results_df (pd.DataFrame): Results DataFrame from analyze_resumes
            
        Returns:
            Dict[str, Any]: Summary statistics
        """
        if results_df.empty:
            return {"error": "No results to summarize"}
        
        summary = {
            'total_resumes': len(results_df),
            'average_similarity': float(results_df['similarity_score'].mean()),
            'max_similarity': float(results_df['similarity_score'].max()),
            'min_similarity': float(results_df['similarity_score'].min()),
            'std_similarity': float(results_df['similarity_score'].std()),
            'excellent_matches': len(results_df[results_df['similarity_score'] >= 0.8]),
            'good_matches': len(results_df[
                (results_df['similarity_score'] >= 0.6) & 
                (results_df['similarity_score'] < 0.8)
            ]),
            'moderate_matches': len(results_df[
                (results_df['similarity_score'] >= 0.4) & 
                (results_df['similarity_score'] < 0.6)
            ]),
            'weak_matches': len(results_df[
                (results_df['similarity_score'] >= 0.2) & 
                (results_df['similarity_score'] < 0.4)
            ]),
            'poor_matches': len(results_df[results_df['similarity_score'] < 0.2])
        }
        
        return summary
    
    def export_results(self, results_df: pd.DataFrame, output_path: str) -> bool:
        """
        Export results to CSV file.
        
        Args:
            results_df (pd.DataFrame): Results DataFrame
            output_path (str): Output file path
            
        Returns:
            bool: True if export successful
        """
        try:
            # Create a copy for export (remove file_path for privacy)
            export_df = results_df.copy()
            if 'file_path' in export_df.columns:
                export_df = export_df.drop('file_path', axis=1)
            
            export_df.to_csv(output_path, index=False)
            logging.info(f"Results exported to {output_path}")
            return True
            
        except Exception as e:
            logging.error(f"Error exporting results: {str(e)}")
            return False
    
    def get_top_keywords(self, results_df: pd.DataFrame, top_n: int = 10) -> List[Tuple[str, int]]:
        """
        Extract most common keywords from top-ranked resumes.
        
        Args:
            results_df (pd.DataFrame): Results DataFrame
            top_n (int): Number of top resumes to consider
            
        Returns:
            List[Tuple[str, int]]: List of (keyword, frequency) tuples
        """
        if results_df.empty:
            return []
        
        # Get top resumes
        top_resumes = results_df.head(top_n)
        
        # Collect all keywords
        all_keywords = []
        for keywords_str in top_resumes['keywords']:
            if pd.notna(keywords_str):
                keywords = [kw.strip() for kw in keywords_str.split(',')]
                all_keywords.extend(keywords)
        
        # Count frequencies
        keyword_freq = {}
        for keyword in all_keywords:
            if keyword:
                keyword_freq[keyword] = keyword_freq.get(keyword, 0) + 1
        
        # Sort by frequency
        sorted_keywords = sorted(keyword_freq.items(), key=lambda x: x[1], reverse=True)
        
        return sorted_keywords[:top_n]
    
    def compare_resumes(self, resume_files: List[str]) -> pd.DataFrame:
        """
        Compare resumes against each other (for internal analysis).
        
        Args:
            resume_files (List[str]): List of resume file paths
            
        Returns:
            pd.DataFrame: Similarity matrix between resumes
        """
        try:
            # Process all resumes
            resume_texts = []
            resume_names = []
            
            for file_path in resume_files:
                try:
                    doc_data = self.document_processor.extract_text(file_path)
                    processed_text = self.embedding_model.preprocess_text(doc_data['cleaned_text'])
                    
                    resume_texts.append(processed_text)
                    resume_names.append(doc_data['file_name'])
                    
                except Exception as e:
                    logging.error(f"Error processing resume {file_path}: {str(e)}")
                    continue
            
            if len(resume_texts) < 2:
                raise ValueError("Need at least 2 resumes for comparison")
            
            # Generate embeddings
            embeddings = self.embedding_model.generate_embeddings(resume_texts)
            
            # Calculate similarity matrix
            similarity_matrix = cosine_similarity(embeddings)
            
            # Create DataFrame
            df = pd.DataFrame(
                similarity_matrix,
                index=pd.Index(resume_names),
                columns=pd.Index(resume_names)
            )
            
            return df
            
        except Exception as e:
            logging.error(f"Error in resume comparison: {str(e)}")
            raise 