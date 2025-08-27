# Chunghwa Telecom Customer Service API

A FastAPI-based customer service system that uses Ollama's BGE-M3 model for vector similarity search to provide intelligent responses to customer queries about telecom services.

## Features

- **Vector Similarity Search**: Uses BGE-M3 embeddings to find the most relevant service information
- **Comprehensive Service Database**: Includes mobile plans, contract renewals, broadband services, and special offers
- **RESTful API**: Clean FastAPI endpoints for easy integration
- **Real-time Embeddings**: Generates embeddings on-the-fly using Ollama
- **SQLite Database**: Lightweight database for storing service information and embeddings

## Prerequisites

1. **Ollama Installation**: Make sure Ollama is installed and running
   ```bash
   # Install Ollama (if not already installed)
   curl -fsSL https://ollama.ai/install.sh | sh
   
   # Pull BGE-M3 model
   ollama pull bge-m3
   
   # Start Ollama service
   ollama serve
   ```

2. **Python 3.8+**: Required for FastAPI and other dependencies

## Installation

1. Create and activate conda environment:
   ```bash
   conda create -n wt python=3.9
   conda activate wt
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. Run the application:
   ```bash
   # Using the provided startup script (recommended)
   ./start_server.sh
   ```

   Or manually:
   ```bash
   conda activate wt
   python main.py
   ```

   Or using uvicorn directly:
   ```bash
   conda activate wt
   uvicorn main:app --host 0.0.0.0 --port 8000 --reload
   ```

## API Endpoints

### 1. Query Customer Service
**POST** `/query`

Query the customer service system with natural language.

**Request Body:**
```json
{
  "query": "我想要續約iPhone手機有什麼優惠嗎？"
}
```

**Response:**
```json
{
  "query": "我想要續約iPhone手機有什麼優惠嗎？",
  "results": [
    {
      "id": 2,
      "title": "iPhone 15續約優惠",
      "description": "續約中華電信門號可享iPhone 15系列手機優惠價格，搭配5G方案最高折扣15000元",
      "category": "續約優惠",
      "url": "https://www.cht.com.tw/home/consumer/mobile/handset/iphone15",
      "similarity_score": 0.8542
    }
  ],
  "top_match": {
    "id": 2,
    "title": "iPhone 15續約優惠",
    "description": "續約中華電信門號可享iPhone 15系列手機優惠價格，搭配5G方案最高折扣15000元",
    "category": "續約優惠",
    "url": "https://www.cht.com.tw/home/consumer/mobile/handset/iphone15",
    "similarity_score": 0.8542
  }
}
```

### 2. Get All Services
**GET** `/services`

Retrieve all available services in the database.

### 3. Health Check
**GET** `/health`

Check the health status of the API and Ollama connection.

### 4. Root
**GET** `/`

Basic API information.

## Sample Queries

Here are some example queries you can try:

- "我想要5G無限上網方案" (I want a 5G unlimited internet plan)
- "iPhone續約有什麼優惠？" (What iPhone contract renewal offers are available?)
- "學生有什麼優惠方案嗎？" (Are there any student discount plans?)
- "家庭共享方案怎麼申請？" (How to apply for family sharing plans?)
- "國際漫遊費用多少？" (How much does international roaming cost?)
- "光纖網路速度有哪些選擇？" (What fiber internet speed options are available?)

## Database Schema

The system uses SQLite with the following schema:

```sql
CREATE TABLE services (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    title TEXT NOT NULL,
    description TEXT NOT NULL,
    category TEXT NOT NULL,
    url TEXT,
    embedding TEXT NOT NULL  -- JSON string of embedding vector
);
```

## Service Categories

The database includes the following service categories:

- **手機方案** (Mobile Plans): 5G/4G mobile service plans
- **續約優惠** (Contract Renewal): Phone upgrade and contract renewal offers
- **寬頻服務** (Broadband Services): Home internet services
- **特殊方案** (Special Plans): Senior and student plans
- **企業方案** (Enterprise Plans): Business solutions
- **加值服務** (Value-added Services): Additional services like roaming, insurance
- **攜碼優惠** (Number Portability): Offers for switching from other carriers
- **家庭方案** (Family Plans): Family sharing plans

## Architecture

1. **FastAPI Application**: Handles HTTP requests and responses
2. **Ollama Integration**: Generates embeddings using BGE-M3 model
3. **SQLite Database**: Stores service information and embeddings
4. **Vector Similarity Search**: Compares query embeddings with stored embeddings
5. **Cosine Similarity**: Calculates similarity scores between vectors

## Troubleshooting

### Ollama Connection Issues
- Make sure Ollama is running: `ollama serve`
- Verify BGE-M3 model is available: `ollama list`
- Check Ollama is accessible at `http://localhost:11434`

### Database Issues
- Database file `telecom_db.sqlite` will be created automatically
- If you need to reset the database, simply delete the file and restart the application

### Performance Optimization
- Embeddings are cached in the database to avoid regeneration
- Consider using a more robust database (PostgreSQL with vector extensions) for production
- Implement connection pooling for better performance

## Development

To add new services to the database:

1. Modify the `populate_sample_data` method in `TelecomDatabase` class
2. Delete the existing database file to trigger re-initialization
3. Restart the application

## Production Deployment

For production deployment:

1. Use a production WSGI server like Gunicorn
2. Set up proper logging
3. Use environment variables for configuration
4. Consider using PostgreSQL with pgvector extension
5. Implement proper authentication and rate limiting
6. Set up monitoring and health checks

## License

This project is created for demonstration purposes. Please ensure compliance with relevant terms of service and privacy policies when using in production.
