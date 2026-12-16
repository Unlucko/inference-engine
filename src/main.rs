mod activations;
use crate::activations::{Activation, LeakyReLU, ReLU, SiLU, Sigmoid, TanH, TeLU};
use rand::RngExt;

#[derive(Debug)]
pub struct Layer<A: Activation> {
    weights: Vec<f64>,
    biases: Vec<f64>,
    activation: A,
}

impl<A: Activation> Layer<A> {
    fn new(n_neurons: usize, activation: A) -> Self {
        let mut rng = rand::rng();
        let weights: Vec<f64> = (0..n_neurons)
            .map(|_| rng.random_range(-1.0..1.0))
            .collect();
        let biases: Vec<f64> = (0..n_neurons)
            .map(|_| rng.random_range(-1.0..1.0))
            .collect();

        Layer {
            weights,
            biases,
            activation,
        }
    }

    fn forward_pass(&self, input_x: Vec<f64>) -> Vec<f64> {
        let weighted_values: Vec<f64> = input_x
            .iter()
            .zip(self.weights.iter())
            .zip(self.biases.iter())
            .map(|((x, y), z)| (x * y) + z)
            .collect();

        self.activation.forward_pass(weighted_values)
    }
}

pub struct Network<A: Activation> {
    layers: Vec<Layer<A>>,
}

impl<A: Activation> Network<A> {
    fn new(n_layers: usize, layers: Vec<Layer<A>>) -> Self {
        Network { layers }
    }

    fn compile() {}

    fn train() {}

    fn run(&self, input_x: Vec<f64>) -> Vec<f64> {
        self.layers
            .iter()
            .fold(input_x, |acc, layer| layer.forward_pass(acc))
    }
}

fn main() {
    let mut rng = rand::rng();
    let values: Vec<f64> = (0..8).map(|_| rng.random_range(-1.0..1.0)).collect();

    let layer = Layer::new(8, ReLU {});
    let res = layer.forward_pass(values);
    println!("{res:?}")
}
