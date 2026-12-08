#include <cstdio>  
#include <cuda_runtime.h>  


int main() {  
 cudaDeviceProp p;  
 cudaGetDeviceProperties(&p, 0);  
 printf("Device: %s (sm_%d%d)\n", p.name, p.major, p.minor);  
 printf("SMs: %d | L2 Cache: %.2f MB | Shared Mem/SM: %zu KB\n",  
        p.multiProcessorCount, p.l2CacheSize / (1024.0 * 1024.0),  
        p.sharedMemPerMultiprocessor / 1024); 
 printf( "Mem Bus: %d-bit | Mem Clock: %.0f MHz | Theoretical BW: %.2f GB/s \n",  
         p.memoryBusWidth, p.memoryClockRate / 1000.0,  
         2.0 * p.memoryClockRate * (p.memoryBusWidth / 8) / 1.0e6);  
               
return 0;  

}
