from fastapi import FastAPI
from pydantic import BaseModel, Field
import joblib
import numpy as np
import logging
import os

logger = logging.basicConfig(
    level=logging.INFO,
    format="[%(levelname)s > %(asctime)s] %(message)s",
    datefmt='%H:%M:%S',
)


app = FastAPI()
model = joblib.load(os.path.join("artifacts", "model.joblib"))


class IrisInput(BaseModel):
    sepal_length: float = Field(..., description="Sepal length in cm")
    sepal_width: float = Field(..., description="Sepal width in cm")
    petal_length: float = Field(..., description="Petal length in cm")
    petal_width: float = Field(..., description="Petal width in cm")


class IrisOutput(BaseModel):
    prediction: int = Field(..., description="Predicted class of the iris")

@app.post("/predict")
def predict(data: IrisInput):
    input_data = np.array(
        [[
            data.sepal_length, 
            data.sepal_width, 
            data.petal_length,
            data.petal_width
            ]]
    )
    prediction = model.predict(input_data)[0]


    return IrisOutput(prediction=prediction)

