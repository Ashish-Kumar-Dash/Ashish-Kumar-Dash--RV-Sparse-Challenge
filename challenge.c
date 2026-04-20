#include <math.h>
#include <stdio.h>

/*
 * Dense -> CSR + multiply in one go.
 * No heap allocation: every output buffer is owned by the caller.
 *
 * Return codes:
 *   0  success
 *  -1  invalid arguments
 *  -2  CSR buffers are too small
 */
int sparse_multiply(const double* A,
                    int rows,
                    int cols,
                    const double* x,
                    double* y,
                    double* csr_values,
                    int* csr_col_idx,
                    int* csr_row_ptr,
                    int* nnz_out,
                    int max_nnz) {
    int i,j,nnz = 0;
    if (rows<0||cols<0||max_nnz<0){
        return -1;
    }
    if (y == NULL || csr_values == NULL || csr_col_idx == NULL || csr_row_ptr == NULL || nnz_out == NULL) {
        return -1;
    }
    if ((rows>0&& cols>0 && A==NULL) || (cols>0 && x== NULL)) {
        return -1;}
    csr_row_ptr[0] = 0;
    // Pass 1: scan dense matrix and pack non-zeros into CSR arrays.
    for (i=0;i<rows;++i) {
        for (j=0;j<cols;++j) {
            double value = A[(size_t)i * (size_t)cols + (size_t)j];
            if (value == 0.0) {
                continue;
            }
            if (nnz >= max_nnz) {
                return -2;
            }
            csr_values[nnz]=value;
            csr_col_idx[nnz]=j;
            ++nnz;
        }
        csr_row_ptr[i+1]=nnz;
    }

    // Pass 2: multiply CSR row slices with x.
    for (i=0;i<rows;++i) {
        double sum = 0.0;
        int row_start=csr_row_ptr[i];
        int row_end=csr_row_ptr[i+1];

        for (j=row_start;j<row_end;++j) {
            sum += csr_values[j] * x[csr_col_idx[j]];
        }
        y[i] = sum;
    }

    *nnz_out = nnz;
    return 0;
}
static void dense_multiply(const double* A,
                           int rows,
                           int cols,
                           const double* x,
                           double* y_out) {
    int i;
    int j;

    for (i = 0; i < rows; ++i) {
        double sum = 0.0;
        for (j = 0; j < cols; ++j) {
            sum += A[(size_t)i * (size_t)cols + (size_t)j] * x[j];
        }
        y_out[i] = sum;
    }
}

static int almost_equal(double a, double b) {
    const double eps = 1e-9;
    return fabs(a - b) <= eps;
}

int main(void) {
    const int rows = 4;
    const int cols = 5;
    const int max_nnz = rows * cols;

    const double A[] = {
        10.0, 0.0, 0.0, 2.0, 0.0,
        0.0, 3.0, 0.0, 0.0, 0.0,
        4.0, 0.0, 5.0, 0.0, 6.0,
        0.0, 0.0, 0.0, 0.0, 7.0
    };

    const double x[] = {1.0, 2.0, 3.0, 4.0, 5.0};

    double y[4] = {0};
    double y_dense[4] = {0};

    double csr_values[20] = {0};
    int csr_col_idx[20] = {0};
    int csr_row_ptr[5] = {0};
    int nnz = 0;

    const double expected_values[] = {10.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0};
    const int expected_col_idx[] = {0, 3, 1, 0, 2, 4, 4};
    const int expected_row_ptr[] = {0, 2, 3, 6, 7};

    int rc = sparse_multiply(A,
                             rows,
                             cols,
                             x,
                             y,
                             csr_values,
                             csr_col_idx,
                             csr_row_ptr,
                             &nnz,
                             max_nnz);

    if (rc != 0) {
        printf("FAIL: sparse_multiply returned %d\n", rc);
        return 1;
    }

    // Keep a dense reference result so we can sanity-check the sparse path.
    dense_multiply(A, rows, cols, x, y_dense);

    if (nnz != 7) {
        printf("FAIL: expected nnz=7, got nnz=%d\n", nnz);
        return 1;
    }

    for (int i = 0; i < nnz; ++i) {
        if (!almost_equal(csr_values[i], expected_values[i]) ||
            csr_col_idx[i] != expected_col_idx[i]) {
            printf("FAIL: CSR value/index mismatch at k=%d\n", i);
            return 1;
        }
    }

    for (int i = 0; i < rows + 1; ++i) {
        if (csr_row_ptr[i] != expected_row_ptr[i]) {
            printf("FAIL: csr_row_ptr mismatch at i=%d\n", i);
            return 1;
        }
    }

    for (int i = 0; i < rows; ++i) {
        if (!almost_equal(y[i], y_dense[i])) {
            printf("FAIL: output mismatch at row=%d, sparse=%f, dense=%f\n",
                   i,
                   y[i],
                   y_dense[i]);
            return 1;
        }
    }

    // Confirm capacity checks are active.
    {
        double small_values[3] = {0};
        int small_cols[3] = {0};
        int small_row_ptr[5] = {0};
        int small_nnz = 0;

        int small_rc = sparse_multiply(A,
                                       rows,
                                       cols,
                                       x,
                                       y,
                                       small_values,
                                       small_cols,
                                       small_row_ptr,
                                       &small_nnz,
                                       3);
        if (small_rc != -2) {
            printf("FAIL: expected -2 for undersized CSR buffers, got %d\n", small_rc);
            return 1;
        }
    }

    printf("PASS: sparse_multiply produced correct CSR and y = A * x\n");
    printf("nnz = %d\n", nnz);
    printf("y = [");
    for (int i = 0; i < rows; ++i) {
        printf("%g%s", y[i], (i + 1 < rows) ? "," : "");
    }
    printf("]\n");

    return 0;
}
