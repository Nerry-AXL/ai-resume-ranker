"""
Utility Functions Module

Contains helper functions and utilities for the AI Resume Ranker application.
"""

import os
import logging
import tempfile
from typing import List, Dict, Any, Optional
from datetime import datetime
import streamlit as st


def setup_logging(level: str = "INFO") -> None:
    """
    Setup logging configuration for the application.
    
    Args:
        level (str): Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
    """
    logging.basicConfig(
        level=getattr(logging, level.upper()),
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler('app.log')
        ]
    )


def validate_file_upload(uploaded_file, max_size_mb: int = 10) -> tuple[bool, str]:
    """
    Validate an uploaded file.
    
    Args:
        uploaded_file: Streamlit uploaded file object
        max_size_mb (int): Maximum allowed file size in megabytes
        
    Returns:
        tuple[bool, str]: (is_valid, error_message)
    """
    if uploaded_file is None:
        return False, "No file uploaded"
    
    # Check file size
    if uploaded_file.size > max_size_mb * 1024 * 1024:
        return False, f"File size exceeds {max_size_mb}MB limit"
    
    # Check file extension
    allowed_extensions = {'.pdf', '.docx', '.txt'}
    file_extension = os.path.splitext(uploaded_file.name)[1].lower()
    
    if file_extension not in allowed_extensions:
        return False, f"Unsupported file format: {file_extension}"
    
    return True, "File is valid"


def save_uploaded_file(uploaded_file, temp_dir: str) -> str:
    """
    Save an uploaded file to a temporary directory.
    
    Args:
        uploaded_file: Streamlit uploaded file object
        temp_dir (str): Temporary directory path
        
    Returns:
        str: Path to saved file
    """
    try:
        # Create temp directory if it doesn't exist
        os.makedirs(temp_dir, exist_ok=True)
        
        # Generate unique filename
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{timestamp}_{uploaded_file.name}"
        file_path = os.path.join(temp_dir, filename)
        
        # Save file
        with open(file_path, "wb") as f:
            f.write(uploaded_file.getbuffer())
        
        return file_path
        
    except Exception as e:
        logging.error(f"Error saving uploaded file: {str(e)}")
        raise


def cleanup_temp_files(file_paths: List[str]) -> None:
    """
    Clean up temporary files.
    
    Args:
        file_paths (List[str]): List of file paths to delete
    """
    for file_path in file_paths:
        try:
            if os.path.exists(file_path):
                os.remove(file_path)
                logging.info(f"Cleaned up temporary file: {file_path}")
        except Exception as e:
            logging.warning(f"Could not delete temporary file {file_path}: {str(e)}")


def format_similarity_score(score: float) -> str:
    """
    Format similarity score for display.
    
    Args:
        score (float): Similarity score between 0 and 1
        
    Returns:
        str: Formatted score as percentage
    """
    return f"{score:.1%}"


def get_confidence_color(confidence_level: str) -> str:
    """
    Get color for confidence level display.
    
    Args:
        confidence_level (str): Confidence level string
        
    Returns:
        str: Color code for display
    """
    color_map = {
        "Excellent Match": "#28a745",  # Green
        "Good Match": "#17a2b8",       # Blue
        "Moderate Match": "#ffc107",   # Yellow
        "Weak Match": "#fd7e14",       # Orange
        "Poor Match": "#dc3545"        # Red
    }
    
    return color_map.get(confidence_level, "#6c757d")  # Default gray


def create_download_link(df, filename: str, text: str) -> str:
    """
    Create a download link for a DataFrame.
    
    Args:
        df: Pandas DataFrame
        filename (str): Name of the file to download
        text (str): Text to display for the link
        
    Returns:
        str: HTML download link
    """
    csv = df.to_csv(index=False)
    b64 = base64.b64encode(csv.encode()).decode()
    href = f'<a href="data:file/csv;base64,{b64}" download="{filename}">{text}</a>'
    return href


def display_results_summary(summary: Dict[str, Any]) -> None:
    """
    Display analysis results summary in Streamlit.
    
    Args:
        summary (Dict[str, Any]): Summary statistics
    """
    if "error" in summary:
        st.error(summary["error"])
        return
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total Resumes", summary["total_resumes"])
    
    with col2:
        st.metric("Average Score", f"{summary['average_similarity']:.1%}")
    
    with col3:
        st.metric("Best Score", f"{summary['max_similarity']:.1%}")
    
    with col4:
        st.metric("Excellent Matches", summary["excellent_matches"])


def display_keyword_analysis(keywords: List[tuple[str, int]]) -> None:
    """
    Display keyword analysis in Streamlit.
    
    Args:
        keywords (List[tuple[str, int]]): List of (keyword, frequency) tuples
    """
    if not keywords:
        st.info("No keywords to display")
        return
    
    st.subheader("Top Keywords from Best Matches")
    
    # Create a simple bar chart
    keyword_names = [kw[0] for kw in keywords]
    keyword_freqs = [kw[1] for kw in keywords]
    
    # Display as a simple list with frequency
    for i, (keyword, freq) in enumerate(keywords):
        st.write(f"{i+1}. **{keyword}** (appears {freq} times)")


def create_temp_directory() -> str:
    """
    Create a temporary directory for file processing.
    
    Returns:
        str: Path to created temporary directory
    """
    temp_dir = os.path.join(tempfile.gettempdir(), "resume_ranker")
    os.makedirs(temp_dir, exist_ok=True)
    return temp_dir


def get_file_icon(file_extension: str) -> str:
    """
    Get appropriate icon for file type.
    
    Args:
        file_extension (str): File extension
        
    Returns:
        str: Icon emoji or text
    """
    icon_map = {
        '.pdf': '📄',
        '.docx': '📝',
        '.txt': '📄'
    }
    
    return icon_map.get(file_extension.lower(), '📁')


def format_file_size(size_bytes: int) -> str:
    """
    Format file size in human-readable format.
    
    Args:
        size_bytes (int): Size in bytes
        
    Returns:
        str: Formatted size string
    """
    if size_bytes == 0:
        return "0B"
    
    size_names = ["B", "KB", "MB", "GB"]
    i = 0
    current_size = float(size_bytes)
    while current_size >= 1024 and i < len(size_names) - 1:
        current_size = current_size / 1024
        i += 1
    
    return f"{current_size:.1f}{size_names[i]}"


def sanitize_filename(filename: str) -> str:
    """
    Sanitize filename for safe file operations.
    
    Args:
        filename (str): Original filename
        
    Returns:
        str: Sanitized filename
    """
    # Remove or replace unsafe characters
    unsafe_chars = '<>:"/\\|?*'
    for char in unsafe_chars:
        filename = filename.replace(char, '_')
    
    # Limit length
    if len(filename) > 100:
        name, ext = os.path.splitext(filename)
        filename = name[:100-len(ext)] + ext
    
    return filename


def log_usage_stats(job_description_length: int, num_resumes: int, 
                   processing_time: float, model_name: str) -> None:
    """
    Log usage statistics for analysis.
    
    Args:
        job_description_length (int): Length of job description
        num_resumes (int): Number of resumes processed
        processing_time (float): Time taken for processing
        model_name (str): Name of the embedding model used
    """
    log_entry = {
        'timestamp': datetime.now().isoformat(),
        'job_description_length': job_description_length,
        'num_resumes': num_resumes,
        'processing_time_seconds': processing_time,
        'model_name': model_name
    }
    
    logging.info(f"Usage stats: {log_entry}")


# Import base64 for download link function
import base64 