# 🚀 Quick Start Guide

Get the AI Resume Ranker up and running in minutes!

## Prerequisites

- Python 3.10 or higher
- pip package manager
- Git (optional, for cloning)

## Option 1: Local Installation (Recommended for Development)

### 1. Clone or Download the Repository
```bash
git clone <repository-url>
cd AI-Resume-Ranker
```

### 2. Create Virtual Environment
```bash
# On Windows
python -m venv venv
venv\Scripts\activate

# On macOS/Linux
python -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Run the Application
```bash
streamlit run app.py
```

### 5. Open Your Browser
Navigate to `http://localhost:8501`

## Option 2: Docker Installation (Recommended for Production)

### 1. Install Docker
Make sure you have Docker and Docker Compose installed on your system.

### 2. Clone the Repository
```bash
git clone <repository-url>
cd AI-Resume-Ranker
```

### 3. Deploy with Docker
```bash
# Make the deployment script executable (Linux/macOS)
chmod +x deploy.sh

# Deploy the application
./deploy.sh deploy
```

### 4. Access the Application
Open your browser and go to `http://localhost:8501`

## Option 3: Production Deployment

### 1. Deploy with Nginx
```bash
./deploy.sh deploy-prod
```

This will start the application with Nginx reverse proxy on port 80.

## Testing the Installation

Run the test script to verify everything is working:

```bash
python test_setup.py
```

## Using the Application

### 1. Upload Job Description
- Paste the job description text directly, or
- Upload a job description file (PDF, DOCX, TXT)

### 2. Upload Resumes
- Upload multiple resume files (PDF, DOCX, TXT)
- Supported formats: PDF, DOCX, TXT
- Maximum file size: 10MB per file

### 3. Analyze Resumes
- Click "Analyze Resumes" to start the ranking process
- View real-time progress and results

### 4. Review Results
- See ranked resumes with similarity scores
- View extracted keywords and confidence levels
- Download results as CSV

## Example Files

Check the `examples/` directory for sample files:
- `sample_job_description.txt` - Example job description
- `sample_resume_1.txt` - Example resume (Python Developer)
- `sample_resume_2.txt` - Example resume (Data Scientist)

## Troubleshooting

### Common Issues

1. **Import Errors**
   ```bash
   pip install -r requirements.txt
   ```

2. **Model Download Issues**
   - The application will automatically download the required models on first run
   - Ensure you have a stable internet connection

3. **Port Already in Use**
   ```bash
   # Kill existing process on port 8501
   lsof -ti:8501 | xargs kill -9
   ```

4. **Docker Issues**
   ```bash
   # Clean up Docker resources
   ./deploy.sh cleanup
   ```

### Getting Help

- Check the logs: `./deploy.sh logs`
- Run tests: `python test_setup.py`
- Review the full README.md for detailed documentation

## Next Steps

- Customize the application settings in the sidebar
- Explore different embedding models
- Add your own resume and job description files
- Check out the analytics tab for insights

## Support

If you encounter any issues:
1. Check the troubleshooting section above
2. Review the application logs
3. Create an issue in the GitHub repository

Happy ranking! 🎉 