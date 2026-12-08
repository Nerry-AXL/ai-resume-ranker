# AI Resume Ranker

An intelligent Python application that ranks resumes based on their semantic similarity to a job description using advanced NLP techniques.

## Features

- **Multi-format Support**: Upload resumes in PDF or DOCX format
- **Semantic Analysis**: Uses Sentence Transformers for advanced text understanding
- **Smart Ranking**: Ranks resumes by relevance to job description
- **User-friendly UI**: Clean Streamlit interface with drag-and-drop functionality
- **Export Results**: Download rankings as CSV files
- **Keyword Extraction**: Automatically extracts relevant keywords from resumes
- **Real-time Processing**: Instant results with progress indicators

## Use Cases

- **HR Recruiters**: Quickly identify the best candidates for open positions
- **Job Seekers**: Test resume fit before applying to specific roles
- **Career Platforms**: Provide resume optimization feedback
- **Recruitment Agencies**: Streamline candidate screening processes

## Technical Stack

- **Backend**: Python 3.10+
- **Frontend**: Streamlit
- **NLP**: HuggingFace Sentence Transformers
- **File Processing**: PyMuPDF, python-docx
- **Data Management**: Pandas, NumPy
- **Visualization**: Plotly

## Installation

### Prerequisites

- Python 3.10 or higher
- pip package manager

### Setup

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd AI-Resume-Ranker
   ```

2. **Create a virtual environment (recommended)**
   ```bash
   python -m venv venv
   
   # On Windows
   venv\Scripts\activate
   
   # On macOS/Linux
   source venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Run the application**
   ```bash
   streamlit run app.py
   ```

5. **Open your browser**
   Navigate to `http://localhost:8501`

## Usage

1. **Upload Job Description**
   - Paste the job description text or upload a PDF file
   - The system will automatically extract and process the text

2. **Upload Resumes**
   - Drag and drop multiple resume files (PDF/DOCX)
   - Or use the file browser to select files
   - Supported formats: PDF, DOCX

3. **Process and Rank**
   - Click "Analyze Resumes" to start the ranking process
   - View real-time progress and results

4. **Review Results**
   - See ranked resumes with similarity scores
   - View extracted keywords and tags
   - Download results as CSV

## Project Structure

```
AI-Resume-Ranker/
├── app.py                 # Main Streamlit application
├── src/
│   ├── __init__.py
│   ├── document_processor.py    # File parsing and text extraction
│   ├── embedding_model.py       # Sentence transformer implementation
│   ├── similarity_analyzer.py   # Core ranking logic
│   └── utils.py                 # Utility functions
├── assets/
│   ├── css/
│   │   └── style.css           # Custom styling
│   └── images/
│       └── logo.png            # Application logo
├── data/
│   └── .gitkeep               # Placeholder for data files
├── requirements.txt           # Python dependencies
├── README.md                 # Project documentation
└── .gitignore               # Git ignore file
```

## Configuration

The application uses the following default settings:

- **Model**: `all-MiniLM-L6-v2` (fast and accurate)
- **Similarity Metric**: Cosine similarity
- **Max File Size**: 10MB per file
- **Supported Formats**: PDF, DOCX

## Performance

- **Processing Speed**: ~2-3 seconds per resume
- **Accuracy**: High semantic understanding using state-of-the-art transformers
- **Scalability**: Handles multiple resumes efficiently

## Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Support

For support and questions:
- Create an issue in the GitHub repository
- Check the documentation in the code comments
- Review the example usage in the README

## Acknowledgments

- HuggingFace for the Sentence Transformers library
- Streamlit for the web framework
- The open-source community for various supporting libraries 