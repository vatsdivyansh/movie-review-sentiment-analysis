FROM python:3.11

# Set the primary working directory
WORKDIR /code

# Copy the requirements file into the container
COPY ./requirements.txt /code/requirements.txt

# Force install the lightweight CPU-only version of PyTorch first to prevent 2.5GB CUDA blob downloads
RUN pip install --no-cache-dir torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu

# Install the rest of the application requirements
RUN pip install --no-cache-dir --upgrade -r /code/requirements.txt

# Copy the entire project code into the container
COPY . /code

# Shift working directory into the app layer specifically so relative paths (like '../model/') resolve perfectly
WORKDIR /code/app

# Hugging Face Spaces strictly requires applications to expose and bind to port 7860
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "7860"]
