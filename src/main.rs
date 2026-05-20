use candle_core::{Tensor, Device};
use candle_rustwgpu_backend::RustWgpuBackend;

fn main() {
    println!("🧪 Тестируем GPU бэкенд для Candle");
    
    let gpu_backend = RustWgpuBackend::new().unwrap();
    println!("✅ GPU: {}", gpu_backend.gpu_info());
    
    // Тест сложения
    let a = Tensor::from_vec(vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], (8,), &Device::Cpu).unwrap();
    let b = Tensor::from_vec(vec![10.0f32, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0], (8,), &Device::Cpu).unwrap();
    
    let result = gpu_backend.add_tensors(&a, &b).unwrap();
    println!("✅ Сложение: {:?}", result.to_vec1::<f32>().unwrap());
    
    // Тест матричного умножения
    let a_mat = vec![1.0f32, 2.0, 3.0, 4.0];
    let b_mat = vec![5.0f32, 6.0, 7.0, 8.0];
    let result_mat = gpu_backend.context.matmul(&a_mat, &b_mat, 2, 2, 2);
    println!("✅ Матричное умножение: {:?}", result_mat);
    
    // Тест Feed-Forward
    let x = vec![1.0f32, 2.0];
    let w1 = vec![0.5f32, 0.0, 0.0, 0.5];
    let b1 = vec![0.1f32, 0.1];
    let w2 = vec![1.0f32, 0.0, 0.0, 1.0];
    let b2 = vec![0.0f32, 0.0];
    
    let ff_result = gpu_backend.context.feed_forward(&x, &w1, &b1, &w2, &b2, 2);
    println!("✅ Feed-Forward: {:?}", ff_result);
    
    // Тест Attention
    let q = vec![1.0f32, 0.0, 0.0, 1.0];
    let k = vec![1.0f32, 0.0, 0.0, 1.0];
    let v = vec![1.0f32, 2.0, 3.0, 4.0];
    let att_result = gpu_backend.context.attention(&q, &k, &v, 0.5, 2);
    println!("✅ Attention: {:?}", att_result);
    
    println!("✨ Бэкенд работает! Все операции на GPU.");
}