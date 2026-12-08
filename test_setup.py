#!/usr/bin/env python3
"""
Test Setup Script for AI Resume Ranker

This script tests the installation and basic functionality of the AI Resume Ranker application.
"""

import sys
import os
import importlib
import logging
from pathlib import Path

# Add the project root to Python path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

def test_imports():
    """Test if all required packages can be imported."""
    print("🔍 Testing package imports...")
    
    required_packages = [
        'streamlit',
        'sentence_transformers',
        'PyMuPDF',
        'docx',
        'pandas',
        'numpy',
        'scikit-learn',
        'plotly',
        'torch'
    ]
    
    failed_imports = []
    
    for package in required_packages:
        try:
            importlib.import_module(package)
            print(f"  ✅ {package}")
        except ImportError as e:
            print(f"  ❌ {package}: {e}")
            failed_imports.append(package)
    
    if failed_imports:
        print(f"\n❌ Failed to import: {', '.join(failed_imports)}")
        return False
    else:
        print("✅ All packages imported successfully!")
        return True

def test_local_modules():
    """Test if local modules can be imported."""
    print("\n🔍 Testing local modules...")
    
    local_modules = [
        'src.document_processor',
        'src.embedding_model',
        'src.similarity_analyzer',
        'src.utils'
    ]
    
    failed_modules = []
    
    for module in local_modules:
        try:
            importlib.import_module(module)
            print(f"  ✅ {module}")
        except ImportError as e:
            print(f"  ❌ {module}: {e}")
            failed_modules.append(module)
    
    if failed_modules:
        print(f"\n❌ Failed to import local modules: {', '.join(failed_modules)}")
        return False
    else:
        print("✅ All local modules imported successfully!")
        return True

def test_embedding_model():
    """Test the embedding model initialization."""
    print("\n🔍 Testing embedding model...")
    
    try:
        from src.embedding_model import EmbeddingModel
        
        # Test with a smaller model for faster testing
        model = EmbeddingModel("all-MiniLM-L6-v2")
        
        if model.is_available():
            print("  ✅ Embedding model loaded successfully")
            
            # Test embedding generation
            test_text = "This is a test sentence for embedding generation."
            embedding = model.generate_single_embedding(test_text)
            
            if embedding is not None and len(embedding) > 0:
                print(f"  ✅ Embedding generated successfully (dimension: {len(embedding)})")
                return True
            else:
                print("  ❌ Failed to generate embedding")
                return False
        else:
            print("  ❌ Embedding model not available")
            return False
            
    except Exception as e:
        print(f"  ❌ Error testing embedding model: {e}")
        return False

def test_document_processor():
    """Test the document processor."""
    print("\n🔍 Testing document processor...")
    
    try:
        from src.document_processor import DocumentProcessor
        
        processor = DocumentProcessor()
        
        # Test text preprocessing
        test_text = "This is a test document with some content."
        processed_text = processor._clean_text(test_text)
        
        if processed_text:
            print("  ✅ Text preprocessing works")
            
            # Test keyword extraction
            keywords = processor.extract_keywords(test_text, top_n=5)
            
            if keywords:
                print(f"  ✅ Keyword extraction works (found: {len(keywords)} keywords)")
                return True
            else:
                print("  ❌ Keyword extraction failed")
                return False
        else:
            print("  ❌ Text preprocessing failed")
            return False
            
    except Exception as e:
        print(f"  ❌ Error testing document processor: {e}")
        return False

def test_similarity_analyzer():
    """Test the similarity analyzer."""
    print("\n🔍 Testing similarity analyzer...")
    
    try:
        from src.similarity_analyzer import SimilarityAnalyzer
        from src.embedding_model import EmbeddingModel
        from src.document_processor import DocumentProcessor
        
        # Initialize components
        embedding_model = EmbeddingModel("all-MiniLM-L6-v2")
        document_processor = DocumentProcessor()
        analyzer = SimilarityAnalyzer(embedding_model, document_processor)
        
        print("  ✅ Similarity analyzer initialized successfully")
        return True
        
    except Exception as e:
        print(f"  ❌ Error testing similarity analyzer: {e}")
        return False

def test_file_structure():
    """Test if all required files and directories exist."""
    print("\n🔍 Testing file structure...")
    
    required_files = [
        'app.py',
        'requirements.txt',
        'README.md',
        'Dockerfile',
        'docker-compose.yml',
        'src/__init__.py',
        'src/document_processor.py',
        'src/embedding_model.py',
        'src/similarity_analyzer.py',
        'src/utils.py',
        'assets/css/style.css',
        'data/.gitkeep'
    ]
    
    missing_files = []
    
    for file_path in required_files:
        if os.path.exists(file_path):
            print(f"  ✅ {file_path}")
        else:
            print(f"  ❌ {file_path}")
            missing_files.append(file_path)
    
    if missing_files:
        print(f"\n❌ Missing files: {', '.join(missing_files)}")
        return False
    else:
        print("✅ All required files exist!")
        return True

def main():
    """Run all tests."""
    print("🚀 AI Resume Ranker - Setup Test")
    print("=" * 50)
    
    tests = [
        ("File Structure", test_file_structure),
        ("Package Imports", test_imports),
        ("Local Modules", test_local_modules),
        ("Document Processor", test_document_processor),
        ("Embedding Model", test_embedding_model),
        ("Similarity Analyzer", test_similarity_analyzer)
    ]
    
    results = []
    
    for test_name, test_func in tests:
        try:
            result = test_func()
            results.append((test_name, result))
        except Exception as e:
            print(f"❌ {test_name} test failed with exception: {e}")
            results.append((test_name, False))
    
    # Summary
    print("\n" + "=" * 50)
    print("📊 Test Results Summary")
    print("=" * 50)
    
    passed = 0
    total = len(results)
    
    for test_name, result in results:
        status = "✅ PASS" if result else "❌ FAIL"
        print(f"{test_name}: {status}")
        if result:
            passed += 1
    
    print(f"\nOverall: {passed}/{total} tests passed")
    
    if passed == total:
        print("🎉 All tests passed! The setup is ready.")
        print("\nTo run the application:")
        print("  streamlit run app.py")
        print("\nOr use Docker:")
        print("  ./deploy.sh deploy")
        return 0
    else:
        print("⚠️  Some tests failed. Please check the errors above.")
        return 1

if __name__ == "__main__":
    sys.exit(main()) 