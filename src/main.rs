use std::f64;

pub trait Loss {
    fn calc_loss(&self, real_value: Vec<f64>, estimated_value: Vec<f64>) -> f64;
}

pub struct MSE {}

impl Loss for MSE {
    fn calc_loss(&self, real_value: Vec<f64>, estimated_value: Vec<f64>) -> f64 {
        let res: f64 = (1.0 / real_value.len() as f64)
            * real_value
                .iter()
                .zip(estimated_value.iter())
                .map(|(x, y)| (x - y).powi(2))
                .sum::<f64>();
        res
    }
}

pub struct MAE {}

impl Loss for MAE {
    fn calc_loss(&self, real_value: Vec<f64>, estimated_value: Vec<f64>) -> f64 {
        let res = (1.0 / real_value.len() as f64)
            * real_value
                .iter()
                .zip(estimated_value.iter())
                .map(|(x, y)| (x - y).abs())
                .sum::<f64>();
        res
    }
}

pub struct Huber {
    delta: f64,
}

impl Loss for Huber {
    fn calc_loss(&self, real_value: Vec<f64>, estimated_value: Vec<f64>) -> f64 {
        let res = real_value
            .iter()
            .zip(estimated_value.iter())
            .map(|(x, y)| {
                if (x - y).abs() <= self.delta {
                    (1.0 / 2.0) * (x - y).powi(2)
                } else {
                    self.delta * ((x - y).abs() - (1.0 / 2.0) * self.delta)
                }
            })
            .sum();
        res
    }
}

pub struct RMSE {}

impl Loss for RMSE {
    fn calc_loss(&self, real_value: Vec<f64>, estimated_value: Vec<f64>) -> f64 {
        let res: f64 = (1.0 / real_value.len() as f64)
            * real_value
                .iter()
                .zip(estimated_value.iter())
                .map(|(x, y)| (x - y).powi(2))
                .sum::<f64>()
                .powi(1 / 2);
        res
    }
}

pub struct CategoricalCrossEntropy {}

impl Loss for CategoricalCrossEntropy {
    fn calc_loss(&self, real_value: Vec<f64>, estimated_value: Vec<f64>) -> f64 {
        let res = real_value
            .iter()
            .zip(estimated_value.iter())
            .map(|(x, y)| x * y.ln())
            .sum::<f64>();
        -res
    }
}

fn main() {
    let a = vec![1.0, 0.0, 0.0];
    let b = vec![0.7, 0.1, 0.2];
    let loss = CategoricalCrossEntropy {};
    let res = loss.calc_loss(a, b);
    println!("{:?}", res)
}
