# Encoding layer 

## LatLonEncoding

As the name suggests this will encode the lat and lon with many dimensions. This is expected to help the attention mechanism to understand the spatial placement of all the data (mesonet sites in this case) that is coming in. 

We have taken a few considerations in developing this Encoding layer.
1. The Encoder will normalize the latitude and longitude values from the mesonet sites into a subspace by scaling them to a range of 0 to 1 based on the provided minimum and maximum latitude and longitude values. For example, if we focus only on the NY state, the normalization ensures that the latitude and longitude values are distributed proportionally within this range, enhancing the resolution of embeddings for this specific region. This allows the attention mechanism to better distinguish between data points within the NY state, making the spatial relationships more pronounced and easier to interpret.

2. Dimensionality and Padding: We wanted it to be a plug and play model for many usecases. The layer will calculate available dimensions and will add embedding to this space. We compute the available dimensions as a difference between the d_model specified to build the architecture and the input shape. 

In the case where dimensions, the layer will ensure that the dimensionality is adjusted to be a multiple of 4 for computational efficiency. If the available space is not a multiple of 4, the layer will pad the input dimensions accordingly. Allowing more flexibility in the way this layer operates. 

Additionally, the layer uses positional encoding to embed the latitude and longitude information. This encoding is computed using sine and cosine functions, which help the model understand the spatial relationships between different data points. The latitude and longitude are normalized based on the provided minimum and maximum values, ensuring that the embeddings are scaled appropriately for the given region.

The final output of the layer will have a shape of `(batch_size, seq_length, d_model)`, where `d_model` is the specified by the user. This makes the layer flexible and adaptable for various input shapes and model architectures.

In the core of this layer, We are essentially using the positional encoding presented in the original 'Attention is all you need' paper (https://arxiv.org/abs/1706.03762). The only change is we have sines and cosines as seperate entities and we use the positional encoding twice. once for the lat and other for the longitude. We concatenate all the embeddings with the input to produce tensors of the output shape. 

3. Adaptability: The LatLonEncoding layer is designed to be highly adaptable to various datasets and use cases. It allows users to specify the region of interest by providing minimum and maximum latitude and longitude values, enabling the model to focus on specific geographical areas. This adaptability ensures that the embeddings are tailored to the spatial characteristics of the dataset, improving the model's ability to capture meaningful relationships.

The dynamic adjustment of embedding dimensions is performed by calculating the difference between the specified `d_model` and the input shape's last dimension. If this difference is not a multiple of 4, the layer pads the input dimensions to the nearest multiple of 4 for computational efficiency. This ensures that the embeddings are compatible with the architecture while maintaining flexibility for various input shapes.

Moreover, the layer supports dynamic adjustment of the embedding dimensions based on the input data and the specified `d_model`. This ensures compatibility with different architectures and facilitates seamless integration into existing pipelines. The flexibility in handling input shapes and dimensions makes this layer suitable for a wide range of applications, from localized studies to broader geographical analyses.

Code Perspective: 

```python
# Example usage
lat_lon_data = tf.constant([[[40.7128, -74.0060, 24, 32, 48, 52, 124], [34.0522, -118.2437, 24, 32, 48, 52, 124]]], dtype=tf.float32)  # Example lat/lon data - first two dim are lat and lon rest of the dimensions are other data. 

layer = LatLonEncoding(d_model=64, min_lat=30.0, max_lat=50.0, min_lon=-130.0, max_lon=-70.0)
output = layer(lat_lon_data)

print("Output shape:", output.shape)
```

### Explanation of Inputs
1. **`d_model`**: Integer specifying the dimensionality of the output embeddings.
2. **`min_lat`**: Minimum latitude value for normalization.
3. **`max_lat`**: Maximum latitude value for normalization.
4. **`min_lon`**: Minimum longitude value for normalization.
5. **`max_lon`**: Maximum longitude value for normalization.
6. **`inputs`**: A tensor of shape `(batch_size, seq_length, data)` where the last dimension contains latitude, longitude values and other sensor data.

### Output
The output is a tensor of shape `(batch_size, seq_length, d_model)` containing the concatenated input and positional encodings. The latitude and longitude positional encodings are computed separately using sine and cosine functions, and then concatenated with the input tensor along the last dimension. If the resulting dimension does not match the specified `d_model`, the layer pads the tensor with zeros along the last dimension to ensure compatibility. This process ensures that the output tensor is properly aligned with the architecture's requirements while preserving the spatial and input data relationships.

We welcome any feedback or additional information that could enhance the understanding and utility of this layer.