pub trait Activation {
    fn forward_pass(&self, input_x: Vec<f64>) -> Vec<f64>;
}

#[derive(Debug)]
pub struct Linear {}

impl Activation for Linear {
    fn forward_pass(&self, input_x: Vec<f64>) -> Vec<f64> {
        input_x
    }
}

#[derive(Debug)]
pub struct ReLU {}

impl Activation for ReLU {
    fn forward_pass(&self, input_x: Vec<f64>) -> Vec<f64> {
        input_x.iter().map(|&x| x.max(0.0)).collect()
    }
}

#[derive(Debug)]
pub struct LeakyReLU {
    alpha: f64,
}

impl Activation for LeakyReLU {
    fn forward_pass(&self, input_x: Vec<f64>) -> Vec<f64> {
        input_x
            .iter()
            .map(|&x| if x > 0.0 { x } else { x * self.alpha })
            .collect()
    }
}

#[derive(Debug)]
pub struct TeLU {}

impl Activation for TeLU {
    fn forward_pass(&self, input_x: Vec<f64>) -> Vec<f64> {
        input_x.iter().map(|&x| x * x.exp().tanh()).collect()
    }
}

#[derive(Debug)]
pub struct ELU {
    alpha: f64,
}

impl Activation for ELU {
    fn forward_pass(&self, input_x: Vec<f64>) -> Vec<f64> {
        input_x
            .iter()
            .map(|&x| {
                if x > 0.0 {
                    x
                } else {
                    self.alpha * (x.exp() - 1.0)
                }
            })
            .collect()
    }
}

#[derive(Debug)]
pub struct SiLU {}

impl Activation for SiLU {
    fn forward_pass(&self, input_x: Vec<f64>) -> Vec<f64> {
        input_x
            .iter()
            .map(|&x| x * (1.0 / (1.0 + (-x).exp())))
            .collect()
    }
}

#[derive(Debug)]
pub struct Sigmoid {}

impl Activation for Sigmoid {
    fn forward_pass(&self, input_x: Vec<f64>) -> Vec<f64> {
        input_x
            .iter()
            .map(|&x| (1.0 / (1.0 + (-x).exp())))
            .collect()
    }
}

pub struct TanH {}

impl Activation for TanH {
    fn forward_pass(&self, input_x: Vec<f64>) -> Vec<f64> {
        input_x
            .iter()
            .map(|&x| (x.exp() - (-x).exp()) / (x.exp() + (-x).exp()))
            .collect()
    }
}

#[derive(Debug)]
pub struct Softmax {}

impl Activation for Softmax {
    fn forward_pass(&self, input_x: Vec<f64>) -> Vec<f64> {
        let divisor_summation: f64 = input_x.iter().map(|&x| x.exp()).sum();
        input_x
            .iter()
            .map(|&x| x.exp() / divisor_summation)
            .collect()
    }
}
