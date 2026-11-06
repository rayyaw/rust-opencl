use std::ops::Index;

pub trait Matrix<T: Copy>: Index<(usize, usize), Output = T> {
    fn get_row_count(&self) -> usize;
    fn get_column_count(&self) -> usize;
}

#[derive(Debug, PartialEq)]
pub struct DenseMatrix<T: Copy + PartialEq> {
    data: Vec<T>,
    rows: usize,
    cols: usize,
}

impl<T: Copy + PartialEq> DenseMatrix<T> {
    pub fn new(data: &Vec<T>, rows: usize, cols: usize) -> Self {
        assert_eq!(data.len(), rows * cols);

        Self {
            data: data.to_vec(),
            rows: rows,
            cols: cols,
        }
    }

    pub fn raw(&self) -> Vec<T> {
        return self.data.to_vec();
    }
}

impl<T: Copy + PartialEq> Index<(usize, usize)> for DenseMatrix<T> {
    fn index(&self, index: (usize, usize)) -> &T {
        assert!(index.0 < self.rows);
        assert!(index.1 < self.cols);

        return &self.data[index.0 * self.cols + index.1];
    }

    type Output = T;
}

impl<T: Copy + PartialEq> Matrix<T> for DenseMatrix<T> {
    fn get_row_count(&self) -> usize {
        return self.rows;
    }

    fn get_column_count(&self) -> usize {
        return self.cols;
    }
}

#[cfg(test)]
mod tests {
    use half::f16;
    use rand::random_range;

    use super::*;

    #[test]
    fn dense_mm_round_trip() {
        let rows = 20;
        let cols = 50;

        let vector: Vec<f16> = (0..rows * cols)
            .map(|_| f16::from_f32(random_range(0.0..15.0)))
            .collect();

        let matrix = DenseMatrix::new(&vector, rows, cols);

        assert_eq!(matrix.raw(), vector);
        assert_eq!(DenseMatrix::new(&matrix.raw(), rows, cols), matrix);

        assert_eq!(matrix[(0, 0)], vector[0]);
        assert_eq!(matrix[(0, 1)], vector[1]);
        assert_eq!(
            matrix[(rows / 2, cols / 2)],
            vector[(rows / 2 * cols) + cols / 2]
        );
    }
}
