from fastapi import FastAPI, HTTPException
from ai import recognize_hedgehog, transform_image
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import json

LEADERBOARD_JSON = 'data.json' # YES i am using a json file as a production database, PLEASE don't judge me, you have done it too.

def incrementLeaderboard(name):
    if name == "":
        name = "anonymous"
    with open(LEADERBOARD_JSON, 'r') as f:
        data = json.load(f)

    data[name] = data.get(name, 0) + 1

    with open(LEADERBOARD_JSON, 'w') as f:
        json.dump(data, f, indent=4)


class HedgehogRequest(BaseModel):
    name: str
    img: str

app = FastAPI()

origins = [
    "http://localhost",
    "http://localhost:8080",
    "http://localhost:5500",
    "http://127.0.0.1:5500",
    "*",
    "http://*",
    "https://*"
    "https://hedgehog.wirkaufenralfschuhmacher.de",
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/api/leaderboard")
async def getLeaderboard():
    data = json.loads(open(LEADERBOARD_JSON).read())
    return(data)

@app.post("/api/isitahedgehog")
async def isitahedgehog(data: HedgehogRequest): # Needs username and image in the body
    result, confidence = recognize_hedgehog(transform_image(data.img))
    if result == "yes":
        incrementLeaderboard(data.name)
    print(confidence, result)
    return result