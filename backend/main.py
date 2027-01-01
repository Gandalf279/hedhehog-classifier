from fastapi import FastAPI, HTTPException
from ai import recognize_hedgehog
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

def addToLeaderboard(name, value):
    print('a')

class HedgehogRequest(BaseModel):
    name: str
    img: str

app = FastAPI()

origins = [
    "http://localhost",
    "http://localhost:8080",
    "http://localhost:5500",
    "*",
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
async def root():
    return {"message": "Hello World"}

@app.get("/leaderboard")
async def getLeaderboard():
    raise HTTPException(status_code=501, detail="Not Implemented yet!")

@app.post("/isitahedgehog")
async def isitahedgehog(data: HedgehogRequest): # Needs username and image in the body
    result = recognize_hedgehog(data.img)
    addToLeaderboard(data.name, result)
    return result