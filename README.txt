####################################################################
# gf2_cuda: implemented bit packing and use of XOR instead of integer addition and modulo operation, and no need for partial pivoting kernel             
Major speedup: Bit packing + pivot reuse 
################################################################

## build
make generator

### make datasets 
## folder, m, n, number of matrix, seed
# matrix size m=2n with doubling n
./matrix_generator datasets_new 1024 512 3 123

./matrix_generator datasets_new 2048 1024 3 123

./matrix_generator datasets_new 4096 2048 3 123

./matrix_generator datasets_new 8192 4096 3 123

./matrix_generator datasets_new 16384 8192 3 123

./matrix_generator datasets_new 32768 16384 3 123

# execute test
make

# for all matrices in the matrix folder, we run the gauss elimination, check RREF results(validity)
# store result log in datasets/results/
# time is saved in summary_all.tsv
# repeat 7 times 
srun -p class2 -N 1 --gres=gpu:1 bash test.sh datasets 7 all


####################### A command that executes by changing the unit of elimination tiles within a bit pack (the code performs tile-wise elimination on bit-packed data)
# build first before execution
make -B row_reduce


# (32,8,1) block dim

srun -p class2 -N 1 --gres=gpu:1 \
  env GF2_BLOCK_HANDLE_ROW=0 GF2_TILE_WORDS=32 GF2_TILE_ROWS=8 \
  bash test.sh datasets_single 7 all


# (64,4,1) block dim

srun -p class2 -N 1 --gres=gpu:1 \
  env GF2_BLOCK_HANDLE_ROW=0 GF2_TILE_WORDS=64 GF2_TILE_ROWS=4 \
  bash test.sh datasets_single 7 all


# (16,16,1) block dim

srun -p class2 -N 1 --gres=gpu:1 \
  env GF2_BLOCK_HANDLE_ROW=0 GF2_TILE_WORDS=16 GF2_TILE_ROWS=16 \
  bash test.sh datasets_single 7 all



# (256,1,1) block dim

srun -p class2 -N 1 --gres=gpu:1 \
  env GF2_BLOCK_HANDLE_ROW=0 GF2_TILE_WORDS=256 GF2_TILE_ROWS=1 \
  bash test.sh datasets_single 7 all


# (1,256,1) block dim

srun -p class2 -N 1 --gres=gpu:1 \
  env GF2_BLOCK_HANDLE_ROW=0 GF2_TILE_WORDS=1 GF2_TILE_ROWS=256 \
  bash test.sh datasets_single 7 all


####################################### Perform row-wise elimination on bit-packed data 
srun -p class2 -N 1 --gres=gpu:1 \
  env GF2_BLOCK_HANDLE_ROW=1 GF2_ROW_THREADS=256 \
  bash test.sh datasets_single 7 all


# how to see the results
# go to datasets or datasets_new folder

#### how to open .tsv file!
sed ':x s/\(^\|\t\)\t/\1 \t/; t x' < [file name].tsv | column -t -s $'\t'
sed ':x s/\(^\|\t\)\t/\1 \t/; t x' < summary_all.tsv | column -t -s $'\t'

sed ':x s/\(^\|\t\)\t/\1 \t/; t x' < summary.tsv | column -t -s $'\t'


## Files

- row_reduce.cu                    
 Bit-packed version of GPU gauss elimination
- gf2.h                                    
Header files including printing bits/text helper functions
- matrix_generator.c                                      
Generate random matrices from known RREF with fixed rank
- test.c                                       
Check the dimensions of the matrix obtained via Gaussian elimination (resulting in an RREF) and the ground truth RREF file, and verify that the ground truth is a valid RREF. 
After copying the GPU results to the CPU, check for an exact match across all packed words, as well as a match in the rank. 
If the comparison with the ground truth fails, output the rank and the position of the first discrepancy, then terminate with a non-zero status.
- Makefile, test.sh                                    
Execute helper for class GPU (referenced by class project Makefile & test.sh)



## Baseline
LINAC                 
https://github.com/GDeLaurentis/linac


GPU baseline                        
https://github.com/blueSparrow2000/LINAC-baseline-
















