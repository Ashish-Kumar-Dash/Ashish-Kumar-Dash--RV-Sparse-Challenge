# RV-Sparse Coding Challenge - Ashish Kumar Dash

This repository contains a complete zero allocation solution for sparse matrix-vector multiplication using Compressed Sparse Row (CSR) extraction.

## What Is Implemented

File: `challenge.c`

Implemented function:

```c
int sparse_multiply(const double *A,
										int rows,
										int cols,
										const double *x,
										double *y,
										double *csr_values,
										int *csr_col_idx,
										int *csr_row_ptr,
										int *nnz_out,
										int max_nnz);
```

The function does all of the following in one call:

1. Scans dense row-major matrix `A`.
2. Extracts non-zeros into caller-provided CSR buffers:
	 - `csr_values`
	 - `csr_col_idx`
	 - `csr_row_ptr`
3. Computes `y = A * x` using the extracted CSR representation.
4. Stores output in caller-provided `y`.

No dynamic memory allocation is performed (`malloc`, `calloc`, `realloc`, `free` are never used).

## Error Handling

Return codes:

- `0`: success
- `-1`: invalid arguments (null pointers where required, negative dimensions, etc.)
- `-2`: CSR buffers too small (`max_nnz` is not enough for discovered non-zero count)

## Algorithm Reasoning

### CSR Extraction

- Initialize `csr_row_ptr[0] = 0`.
- For each row `i` and column `j`:
	- If `A[i * cols + j] != 0`, append:
		- value to `csr_values[nnz]`
		- column index `j` to `csr_col_idx[nnz]`
		- increment `nnz`
- Set `csr_row_ptr[i + 1] = nnz` after each row.

This guarantees each row's non-zero segment is:

`k in [csr_row_ptr[i], csr_row_ptr[i+1])`

### Sparse Multiply from CSR

For each row `i`:

```text
sum = 0
for k from csr_row_ptr[i] to csr_row_ptr[i+1]-1:
		sum += csr_values[k] * x[csr_col_idx[k]]
y[i] = sum
```

### Complexity

- CSR extraction: `O(rows * cols)`
- Multiply from CSR: `O(nnz)`
- Total: `O(rows * cols + nnz)`
- Extra space: `O(1)` auxiliary (excluding caller-provided buffers)

## Included Test Harness

`challenge.c` includes `main()` that validates:

1. CSR arrays (`values`, `col_idx`, `row_ptr`) match expected output.
2. Vector result `y` matches dense multiplication reference.
3. Undersized CSR buffer path returns `-2`.

## Build And Run

From repository root:

```bash
gcc -lm -o run challenge.c
./run
```

Expected output is a PASS line with `nnz` and resulting vector `y`.