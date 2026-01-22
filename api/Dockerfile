FROM tensorflow/tensorflow:latest
WORKDIR /app
RUN pip install fastapi uvicorn
RUN pip install python-multipart
RUN pip install pandas numpy
COPY . /app
EXPOSE 8080
CMD ["uvicorn", "api_v2:app", "--host", "0.0.0.0", "--port", "8080", "--reload"]
