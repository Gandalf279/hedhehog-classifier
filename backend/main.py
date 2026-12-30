from fastapi import FastAPI, HTTPException
from ai import recognize_hedgehog

app = FastAPI()


@app.get("/")
async def root():
    return {"message": "Hello World"}

@app.get("/leaderboard")
async def getLeaderboard():
    raise HTTPException(status_code=501, detail="Not Implemented yet!")

@app.get("/isitahedgehog")
async def isitahedgehog(user: User, img: Image): # Needs username and image in the body
    return recognize_hedgehog("image")