#include <iostream>          
#include <vector>             
#include <cmath>              
#include <chrono>             
#include <iomanip>           
#include <unistd.h>           
#include <mpi.h>              

using namespace std;
using namespace chrono;


double generate_ecg_sample(double t) {
    double p_wave = 0.1 * sin(2 * M_PI * 1.2 * t) * exp(-pow((t - 0.2)/0.05, 2));
    double qrs = 0.8 * exp(-pow((t - 0.5)/0.03, 2)) * sin(2 * M_PI * 8 * t);
    double t_wave = 0.3 * exp(-pow((t - 0.7)/0.1, 2));
    double baseline = 0.05 * sin(2 * M_PI * 0.2 * t);
    double noise = 0.02 * ((double)rand() / RAND_MAX - 0.5);
    
    return p_wave + qrs + t_wave + baseline + noise;
}






void compute_spectrum(const vector<double>& window, int window_size) {
    int heavy_ops = 500 * window_size * (int)log2(window_size); 
    volatile double dummy = 0.0;
    for (int i = 0; i < heavy_ops; i++) {
        dummy += sin(window[i % window_size]) * exp(-0.0001 * i);
    }
}


void draw_waveform(const vector<double>& window, int window_size) {
    volatile double dummy = 0.0;
    for (int i = 0; i < window_size * 10; i++) {
        dummy += window[i % window_size] * 0.001; 
    }
}

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);   
    MPI_Comm_size(MPI_COMM_WORLD, &size);   

    
    const int WINDOW_SIZE = 128;               
    const int SHIFT = 32;                     
    const int SAMPLES_PER_BATCH = 40;          
    const double DT = 1.0 / 960.0;             
    const double SIGNAL_DURATION_SEC = 6.0;  
    const int TOTAL_SAMPLES = (int)(SIGNAL_DURATION_SEC * 960);  
    const int TOTAL_WINDOWS = (TOTAL_SAMPLES - WINDOW_SIZE) / SHIFT + 1;  

    
    if (size == 1 && rank == 0) {
        cout << "Running SERIAL (single process, no MPI parallelism).\n";
        vector<double> buffer;           
        double current_time = 0.0;
        int windows_processed = 0;

        auto start = steady_clock::now();   

        
        for (int batch = 0; batch < TOTAL_WINDOWS * SHIFT / SAMPLES_PER_BATCH + 10; batch++) {
            for (int i = 0; i < SAMPLES_PER_BATCH; i++) {
                buffer.push_back(generate_ecg_sample(current_time));
                current_time += DT;
            }
            while (buffer.size() >= WINDOW_SIZE) {
                vector<double> win(buffer.begin(), buffer.begin() + WINDOW_SIZE);
                draw_waveform(win, WINDOW_SIZE);      
                compute_spectrum(win, WINDOW_SIZE);   
                buffer.erase(buffer.begin(), buffer.begin() + SHIFT);
                windows_processed++;
                if (windows_processed >= TOTAL_WINDOWS) break;
            }
            if (windows_processed >= TOTAL_WINDOWS) break;
            usleep(40000);   
        }

        auto end = steady_clock::now();
        double serial_ms = duration_cast<microseconds>(end - start).count() / 1000.0;
        cout << "Serial processed " << TOTAL_WINDOWS << " windows in " << serial_ms << " ms" << endl;
        MPI_Finalize();
        return 0;
    }

    if (size < 2) {
        if (rank == 0)
            cerr << "Parallel mode requires at least 2 processes. Use -np 2 or more.\n";
        MPI_Finalize();
        return 1;
    }

    
    if (rank == 0) {
        cout << "Parallel mode: Master (rank 0) does waveform drawing, sends windows to rank 1 for spectrum.\n";
        vector<double> buffer;
        double current_time = 0.0;
        int windows_processed = 0;
        auto start = steady_clock::now();

        
        for (int batch = 0; batch < TOTAL_WINDOWS * SHIFT / SAMPLES_PER_BATCH + 10; batch++) {
            for (int i = 0; i < SAMPLES_PER_BATCH; i++) {
                buffer.push_back(generate_ecg_sample(current_time));
                current_time += DT;
            }
            while (buffer.size() >= WINDOW_SIZE) {
                vector<double> win(buffer.begin(), buffer.begin() + WINDOW_SIZE);
                draw_waveform(win, WINDOW_SIZE);

                int win_sz = win.size();
                MPI_Send(&win_sz, 1, MPI_INT, 1, 0, MPI_COMM_WORLD);   
                MPI_Send(win.data(), win_sz, MPI_DOUBLE, 1, 1, MPI_COMM_WORLD); 

                buffer.erase(buffer.begin(), buffer.begin() + SHIFT);
                windows_processed++;
                if (windows_processed >= TOTAL_WINDOWS) break;
            }
            if (windows_processed >= TOTAL_WINDOWS) break;
            usleep(40000);   
        }

        
        int stop = 0;
        MPI_Send(&stop, 1, MPI_INT, 1, 0, MPI_COMM_WORLD);

        auto end = steady_clock::now();
        double master_ms = duration_cast<microseconds>(end - start).count() / 1000.0;
        cout << "[Master] Processed " << windows_processed << " windows (waveform) in " << master_ms << " ms" << endl;
    }
    else if (rank == 1) {
        cout << "[Worker 1] Spectrum calculator started.\n";
        int windows_processed = 0;
        auto start = steady_clock::now();

        while (true) {
            int win_sz;
            MPI_Recv(&win_sz, 1, MPI_INT, 0, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            if (win_sz == 0) break;

            vector<double> win(win_sz);
            MPI_Recv(win.data(), win_sz, MPI_DOUBLE, 0, 1, MPI_COMM_WORLD, MPI_STATUS_IGNORE);

        
            compute_spectrum(win, win_sz);
            windows_processed++;
        }

        auto end = steady_clock::now();
        double worker_ms = duration_cast<microseconds>(end - start).count() / 1000.0;
        cout << "[Worker 1] Processed " << windows_processed << " windows (spectrum) in " << worker_ms << " ms" << endl;
    }

    
    MPI_Finalize();
    return 0;
}