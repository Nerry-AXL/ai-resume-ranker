#!/bin/bash

# AI Resume Ranker Deployment Script
# This script helps deploy the application using Docker

set -e

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Function to print colored output
print_status() {
    echo -e "${BLUE}[INFO]${NC} $1"
}

print_success() {
    echo -e "${GREEN}[SUCCESS]${NC} $1"
}

print_warning() {
    echo -e "${YELLOW}[WARNING]${NC} $1"
}

print_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

# Check if Docker is installed
check_docker() {
    if ! command -v docker &> /dev/null; then
        print_error "Docker is not installed. Please install Docker first."
        exit 1
    fi
    
    if ! command -v docker-compose &> /dev/null; then
        print_error "Docker Compose is not installed. Please install Docker Compose first."
        exit 1
    fi
    
    print_success "Docker and Docker Compose are installed"
}

# Create necessary directories
create_directories() {
    print_status "Creating necessary directories..."
    
    mkdir -p data/uploads
    mkdir -p data/results
    mkdir -p logs
    mkdir -p ssl
    
    print_success "Directories created successfully"
}

# Build and start the application
deploy_application() {
    print_status "Building and starting the application..."
    
    # Stop existing containers
    docker-compose down 2>/dev/null || true
    
    # Build and start
    docker-compose up --build -d
    
    print_success "Application deployed successfully!"
}

# Deploy with production settings
deploy_production() {
    print_status "Deploying with production settings..."
    
    # Stop existing containers
    docker-compose down 2>/dev/null || true
    
    # Build and start with nginx
    docker-compose --profile production up --build -d
    
    print_success "Production deployment completed!"
}

# Check application status
check_status() {
    print_status "Checking application status..."
    
    if docker-compose ps | grep -q "Up"; then
        print_success "Application is running"
        echo "Access the application at: http://localhost:8501"
    else
        print_error "Application is not running"
        exit 1
    fi
}

# View logs
view_logs() {
    print_status "Showing application logs..."
    docker-compose logs -f
}

# Stop the application
stop_application() {
    print_status "Stopping the application..."
    docker-compose down
    print_success "Application stopped"
}

# Clean up
cleanup() {
    print_status "Cleaning up Docker resources..."
    docker-compose down -v --remove-orphans
    docker system prune -f
    print_success "Cleanup completed"
}

# Show help
show_help() {
    echo "AI Resume Ranker Deployment Script"
    echo ""
    echo "Usage: $0 [COMMAND]"
    echo ""
    echo "Commands:"
    echo "  deploy          Deploy the application (development mode)"
    echo "  deploy-prod     Deploy the application with nginx (production mode)"
    echo "  status          Check application status"
    echo "  logs            View application logs"
    echo "  stop            Stop the application"
    echo "  cleanup         Clean up Docker resources"
    echo "  help            Show this help message"
    echo ""
    echo "Examples:"
    echo "  $0 deploy       # Deploy in development mode"
    echo "  $0 deploy-prod  # Deploy in production mode"
    echo "  $0 status       # Check if application is running"
}

# Main script logic
main() {
    case "${1:-help}" in
        "deploy")
            check_docker
            create_directories
            deploy_application
            check_status
            ;;
        "deploy-prod")
            check_docker
            create_directories
            deploy_production
            check_status
            ;;
        "status")
            check_status
            ;;
        "logs")
            view_logs
            ;;
        "stop")
            stop_application
            ;;
        "cleanup")
            cleanup
            ;;
        "help"|*)
            show_help
            ;;
    esac
}

# Run main function with all arguments
main "$@" 