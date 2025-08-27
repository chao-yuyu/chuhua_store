from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import requests
import numpy as np
import sqlite3
import json
from typing import List, Dict, Optional
import asyncio
from contextlib import asynccontextmanager

app = FastAPI(title="Chunghwa Telecom Customer Service API", version="1.0.0")

# Database setup
DATABASE_PATH = "telecom_db.sqlite"

class QueryRequest(BaseModel):
    query: str

class ServiceInfo(BaseModel):
    id: int
    title: str
    description: str
    category: str
    url: Optional[str] = None
    similarity_score: float

class QueryResponse(BaseModel):
    query: str
    results: List[ServiceInfo]
    top_match: Optional[ServiceInfo] = None
    fallback_message: Optional[str] = None
    suggested_queries: Optional[List[str]] = None

class OllamaEmbedding:
    def __init__(self, base_url: str = "http://localhost:11434"):
        self.base_url = base_url
        self.model = "bge-m3"
    
    async def get_embedding(self, text: str) -> List[float]:
        """Get embedding vector from Ollama BGE-M3 model"""
        try:
            response = requests.post(
                f"{self.base_url}/api/embeddings",
                json={
                    "model": self.model,
                    "prompt": text
                },
                timeout=30
            )
            response.raise_for_status()
            result = response.json()
            return result.get("embedding", [])
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Failed to get embedding: {str(e)}")

class TelecomDatabase:
    def __init__(self):
        self.init_database()
    
    def init_database(self):
        """Initialize SQLite database with telecom service data"""
        conn = sqlite3.connect(DATABASE_PATH)
        cursor = conn.cursor()
        
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS services (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                title TEXT NOT NULL,
                description TEXT NOT NULL,
                category TEXT NOT NULL,
                url TEXT,
                embedding TEXT NOT NULL
            )
        ''')
        
        # Check if data already exists
        cursor.execute("SELECT COUNT(*) FROM services")
        if cursor.fetchone()[0] == 0:
            self.populate_sample_data(cursor)
        
        conn.commit()
        conn.close()
    
    def populate_sample_data(self, cursor):
        """Populate database with sample Chunghwa Telecom service data"""
        sample_services = [
            {
                "title": "5G無限上網方案",
                "description": "中華電信5G無限上網方案，提供高速網路服務，月租費1399元起，包含無限上網、通話優惠",
                "category": "手機方案",
                "url": "https://www.cht.com.tw/home/consumer/mobile/rate-plan/5g-unlimited"
            },
            {
                "title": "iPhone 15續約優惠",
                "description": "續約中華電信門號可享iPhone 15系列手機優惠價格，搭配5G方案最高折扣15000元",
                "category": "續約優惠",
                "url": "https://www.cht.com.tw/home/consumer/mobile/handset/iphone15"
            },
            {
                "title": "家用光纖上網",
                "description": "中華電信光纖上網服務，提供100M/300M/500M/1G多種速率選擇，穩定高速連線",
                "category": "寬頻服務",
                "url": "https://www.cht.com.tw/home/consumer/internet/broadband"
            },
            {
                "title": "長者關懷方案",
                "description": "專為65歲以上長者設計的優惠方案，月租費588元，包含通話分鐘數及簡訊",
                "category": "特殊方案",
                "url": "https://www.cht.com.tw/home/consumer/mobile/rate-plan/senior"
            },
            {
                "title": "學生專案",
                "description": "學生身分驗證後可享專屬優惠，4G/5G方案最低299元起，含網路流量及通話",
                "category": "特殊方案",
                "url": "https://www.cht.com.tw/home/consumer/mobile/rate-plan/student"
            },
            {
                "title": "企業包月方案",
                "description": "企業用戶專屬包月方案，提供大流量網路及企業級服務支援",
                "category": "企業方案",
                "url": "https://www.cht.com.tw/home/enterprise/mobile"
            },
            {
                "title": "國際漫遊服務",
                "description": "出國旅遊或商務可申請國際漫遊，多國家地區涵蓋，日租型或包月型選擇",
                "category": "加值服務",
                "url": "https://www.cht.com.tw/home/consumer/mobile/value-added/roaming"
            },
            {
                "title": "手機保險服務",
                "description": "手機意外損壞或遺失保障，月付少許費用即可享有維修或換機服務",
                "category": "加值服務",
                "url": "https://www.cht.com.tw/home/consumer/mobile/value-added/insurance"
            },
            {
                "title": "門號攜碼優惠",
                "description": "他網攜碼到中華電信可享優惠，手機補貼最高20000元，多種方案選擇",
                "category": "攜碼優惠",
                "url": "https://www.cht.com.tw/home/consumer/mobile/mnp"
            },
            {
                "title": "家庭共享方案",
                "description": "一個主約搭配多個副約，全家共享網路流量，經濟實惠的家庭方案",
                "category": "家庭方案",
                "url": "https://www.cht.com.tw/home/consumer/mobile/rate-plan/family"
            }
        ]
        
        # For now, insert with dummy embeddings - these will be updated when Ollama is available
        for service in sample_services:
            dummy_embedding = json.dumps([0.0] * 1024)  # BGE-M3 typical dimension
            cursor.execute('''
                INSERT INTO services (title, description, category, url, embedding)
                VALUES (?, ?, ?, ?, ?)
            ''', (service["title"], service["description"], service["category"], 
                  service["url"], dummy_embedding))
    
    def get_all_services(self) -> List[Dict]:
        """Get all services from database"""
        conn = sqlite3.connect(DATABASE_PATH)
        cursor = conn.cursor()
        
        cursor.execute('''
            SELECT id, title, description, category, url, embedding
            FROM services
        ''')
        
        services = []
        for row in cursor.fetchall():
            services.append({
                "id": row[0],
                "title": row[1],
                "description": row[2],
                "category": row[3],
                "url": row[4],
                "embedding": json.loads(row[5])
            })
        
        conn.close()
        return services
    
    def update_service_embedding(self, service_id: int, embedding: List[float]):
        """Update embedding for a specific service"""
        conn = sqlite3.connect(DATABASE_PATH)
        cursor = conn.cursor()
        
        cursor.execute('''
            UPDATE services SET embedding = ? WHERE id = ?
        ''', (json.dumps(embedding), service_id))
        
        conn.commit()
        conn.close()

class SimilaritySearch:
    def __init__(self, ollama_embedding: OllamaEmbedding, database: TelecomDatabase):
        self.ollama = ollama_embedding
        self.database = database
    
    def cosine_similarity(self, vec1: List[float], vec2: List[float]) -> float:
        """Calculate cosine similarity between two vectors"""
        try:
            vec1 = np.array(vec1)
            vec2 = np.array(vec2)
            
            dot_product = np.dot(vec1, vec2)
            norm1 = np.linalg.norm(vec1)
            norm2 = np.linalg.norm(vec2)
            
            if norm1 == 0 or norm2 == 0:
                return 0.0
            
            return dot_product / (norm1 * norm2)
        except Exception:
            return 0.0
    
    async def search_similar_services(self, query: str, top_k: int = 5) -> List[ServiceInfo]:
        """Search for similar services based on query"""
        # Get query embedding
        query_embedding = await self.ollama.get_embedding(query)
        
        if not query_embedding:
            raise HTTPException(status_code=500, detail="Failed to generate query embedding")
        
        # Get all services from database
        services = self.database.get_all_services()
        
        # Calculate similarities
        results = []
        for service in services:
            similarity = self.cosine_similarity(query_embedding, service["embedding"])
            
            results.append(ServiceInfo(
                id=service["id"],
                title=service["title"],
                description=service["description"],
                category=service["category"],
                url=service["url"],
                similarity_score=round(similarity, 4)
            ))
        
        # Sort by similarity score and return top_k
        results.sort(key=lambda x: x.similarity_score, reverse=True)
        return results[:top_k]

# Initialize components
ollama_embedding = OllamaEmbedding()
telecom_db = TelecomDatabase()
similarity_search = SimilaritySearch(ollama_embedding, telecom_db)

@app.on_event("startup")
async def startup_event():
    """Initialize embeddings for existing data on startup"""
    print("Initializing Chunghwa Telecom Customer Service API...")
    
    # Try to update embeddings for services that have dummy embeddings
    try:
        services = telecom_db.get_all_services()
        for service in services:
            # Check if embedding is dummy (all zeros)
            if all(x == 0.0 for x in service["embedding"]):
                print(f"Updating embedding for: {service['title']}")
                text_to_embed = f"{service['title']} {service['description']}"
                embedding = await ollama_embedding.get_embedding(text_to_embed)
                if embedding:
                    telecom_db.update_service_embedding(service["id"], embedding)
        print("Embeddings updated successfully!")
    except Exception as e:
        print(f"Warning: Could not update embeddings on startup: {e}")
        print("Make sure Ollama is running with BGE-M3 model loaded")

@app.get("/")
async def root():
    return {
        "message": "Chunghwa Telecom Customer Service API", 
        "version": "1.0.0",
        "description": "AI-powered customer service using BGE-M3 embeddings"
    }

@app.post("/query", response_model=QueryResponse)
async def query_customer_service(request: QueryRequest):
    """
    Query customer service information using vector similarity search
    """
    try:
        # Search for similar services
        similar_services = await similarity_search.search_similar_services(
            request.query, top_k=5
        )
        
        if not similar_services:
            raise HTTPException(status_code=404, detail="No relevant services found")
        
        # Check if the top similarity score is too low (threshold: 0.4)
        SIMILARITY_THRESHOLD = 0.4
        top_match = similar_services[0]
        
        if top_match.similarity_score < SIMILARITY_THRESHOLD:
            # Return friendly fallback response with suggestions
            suggested_queries = [
                "我想要5G無限上網方案",
                "iPhone續約有什麼優惠？",
                "學生有什麼優惠方案嗎？",
                "家庭共享方案怎麼申請？",
                "國際漫遊費用多少？",
                "光纖網路速度有哪些選擇？",
                "長者有什麼特別的方案嗎？",
                "手機保險服務怎麼申請？"
            ]
            
            return QueryResponse(
                query=request.query,
                results=similar_services,
                top_match=None,
                fallback_message="抱歉，我沒有找到與您查詢內容完全相關的服務資訊。您可以換個方式詢問，例如：",
                suggested_queries=suggested_queries
            )
        
        return QueryResponse(
            query=request.query,
            results=similar_services,
            top_match=top_match
        )
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Query processing failed: {str(e)}")

@app.get("/services")
async def get_all_services():
    """Get all available services"""
    try:
        services = telecom_db.get_all_services()
        return {"services": services}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to fetch services: {str(e)}")

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    try:
        # Test Ollama connection
        test_embedding = await ollama_embedding.get_embedding("test")
        ollama_status = "connected" if test_embedding else "disconnected"
    except:
        ollama_status = "disconnected"
    
    return {
        "status": "healthy",
        "ollama_status": ollama_status,
        "database_status": "connected"
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
