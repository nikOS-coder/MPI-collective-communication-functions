#include "mpi.h"
#include <stdio.h>
#include <stdlib.h>

typedef struct {
  float value;
  int index;
}ValPos;

void main_func(int, int);

int main(int argc, char** argv) {
  int check = MPI_Init(&argc, &argv);
  if(check != 0) {
    printf("mpi initialization error\n");
    MPI_Abort(MPI_COMM_WORLD, check);
  }

  int my_rank, size;

  MPI_Comm_rank(MPI_COMM_WORLD, &my_rank);
  MPI_Comm_size(MPI_COMM_WORLD, &size);

  int choice = 0;
  do {
    if(my_rank == 0) {
       printf("Welcome to the menu\n");
       printf("[1]... Use main function\n");
       printf("[2]... Exit\n");
       printf("select -> ");
       fflush(stdout);
       scanf("%d", &choice);
    }

    MPI_Bcast(&choice, 1, MPI_INT, 0, MPI_COMM_WORLD);
    switch(choice) {
      case 1: main_func(my_rank, size); break;
      case 2: break;
      default: break;
    }
  }while(choice != 2);

  MPI_Finalize();
  return 0;
}

void main_func(int my_rank, int size) {
  int len, num, base, rem, offset = 0;
  int local_sum = 0, global_sum, local_min, local_max, max_num, min_num;
  int *vector, *recv, *local_prefix, *prefix_sums;
  float avg, local_var = 0, var;
  float *local_d, *d;
  ValPos local_max_d, global_max_d;
  int my_prefix_sum = 0, prev_prefix_sum, running;
  int *sendcnts, *displs;

  if(my_rank == 0) {
    printf("give the size of the vector\n");
    scanf("%d", &len);
    if(size > len) {
      printf("Make sure you give p < n\n");
      MPI_Abort(MPI_COMM_WORLD, -1);
    } 
    vector = (int*)malloc(sizeof(int) * len);
    for(int i = 0; i < len; i++) {
      printf("number %d -> ", i + 1);
      fflush(stdout);
      scanf("%d", &vector[i]);
    }
  }
  MPI_Bcast(&len, 1, MPI_INT, 0, MPI_COMM_WORLD);

  base = len / size;
  rem = len % size;

  sendcnts = (int*)malloc(sizeof(int) * size);
  displs = (int*)malloc(sizeof(int) * size);
  for(int i = 0; i < size; i++) {
    sendcnts[i] = base + (rem > i ? 1 : 0);
    displs[i] = offset;
    offset += sendcnts[i];
  }

  num = sendcnts[my_rank];
  recv = (int*)malloc(sizeof(int) * num);
 
  MPI_Scatterv(vector, sendcnts, displs, MPI_INT, recv, num, MPI_INT, 0, MPI_COMM_WORLD);
  local_min = recv[0];
  local_max = recv[0];
  for(int i = 0; i < num; i++) {
    local_sum += recv[i];
    if(local_min > recv[i]){
      local_min = recv[i];
    }
    if(local_max < recv[i]) {
      local_max = recv[i];
    }
  }

  MPI_Reduce(&local_sum, &global_sum, 1, MPI_INT, MPI_SUM, 0, MPI_COMM_WORLD);
  MPI_Reduce(&local_max, &max_num, 1, MPI_INT, MPI_MAX, 0, MPI_COMM_WORLD);
  MPI_Reduce(&local_min, &min_num, 1, MPI_INT, MPI_MIN, 0, MPI_COMM_WORLD);

  if(my_rank == 0) {
    avg = (float)global_sum / len;

    putchar('\n');
    printf("max number is %d\n", max_num);
    printf("min number is %d\n", min_num);
    printf("average number is %2f\n", avg);
  }

  MPI_Bcast(&avg, 1, MPI_FLOAT, 0, MPI_COMM_WORLD);
  for (int i = 0; i < num; i++) {
    local_var += (recv[i] - avg) * (recv[i] - avg);
  }
  MPI_Reduce(&local_var, &var, 1, MPI_FLOAT, MPI_SUM, 0, MPI_COMM_WORLD);
  if (my_rank == 0) {
    var /= len;
    printf("var is %2f\n", var);
  }

  MPI_Bcast(&min_num, 1, MPI_INT, 0, MPI_COMM_WORLD);
  MPI_Bcast(&max_num, 1, MPI_INT, 0, MPI_COMM_WORLD);
  local_d = (float*)malloc(sizeof(float) * num);
  for(int i = 0; i < num; i++) {
    local_d[i] = (((float)recv[i] - min_num) / (max_num - min_num)) * 100;
  }
  if(my_rank == 0) {
    d = (float*)malloc(sizeof(float) * len);
  }
  MPI_Gatherv(local_d, num, MPI_FLOAT, d, sendcnts, displs, MPI_FLOAT, 0, MPI_COMM_WORLD);

  if (my_rank == 0) {
    putchar('\n');
    printf("Elements of Δ\n");
    for(int i = 0; i < len; i++) {
      printf("Element %d of Δ is d[%d] = %2f\n", i+1, i+1, d[i]);
    }
  }

  local_max_d.value = local_d[0];
  local_max_d.index = displs[my_rank];
  for(int i = 0; i < num; i++) {
    if(local_max_d.value < local_d[i]) {
      local_max_d.value = local_d[i];
      local_max_d.index = displs[my_rank] + i;
    }
  }
  MPI_Reduce(&local_max_d, &global_max_d, 1, MPI_FLOAT_INT, MPI_MAXLOC, 0, MPI_COMM_WORLD);

  if(my_rank == 0) {
    putchar('\n');
    printf("Largest element od Δ is %2f and it derives from x -> %d from index position -> %d\n", global_max_d.value, vector[global_max_d.index], global_max_d.index + 1);
  }

  MPI_Scan(&local_sum, &my_prefix_sum, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
  prev_prefix_sum = my_prefix_sum - local_sum;

  running = prev_prefix_sum;
  local_prefix = malloc(sizeof(int) * num);
  for(int i = 0; i < num; i++) {
    running += recv[i];
    local_prefix[i] = running;
  }

  if(my_rank == 0) {
    prefix_sums = (int*)malloc(sizeof(int) * len);
  }
  MPI_Gatherv(local_prefix, num, MPI_INT, prefix_sums, sendcnts, displs, MPI_INT, 0, MPI_COMM_WORLD);
  if(my_rank == 0) {
    putchar('\n');
    printf("Prefix sums:\n");
    for(int i = 0; i < len; i++) {
      printf("prefix sum at %d -> %d\n", i+1, prefix_sums[i]);
    }
  }
}

