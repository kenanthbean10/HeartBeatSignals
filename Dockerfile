# Use a lightweight Linux image with a compiler
FROM ubuntu:22.04

# Avoid interactive prompts during installation
ENV DEBIAN_FRONTEND=noninteractive

# Install g++, MPI libraries, and basic utilities
RUN apt-get update && apt-get install -y \
    g++ \
    mpich \
    && rm -rf /var/lib/apt/lists/*

# Set the working directory inside the container
WORKDIR /app

# Copy your C++ code into the container
COPY ecg_mpi_paper_final.cpp .

# Compile the code automatically when building
RUN mpicxx -O3 -o ecg_mpi ecg_mpi_paper_final.cpp -lm

# By default, run the parallel experiment when the container starts
CMD ["mpirun", "-np", "2", "./ecg_mpi"]