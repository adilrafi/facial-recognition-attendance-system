
"""Inspect and validate DeepFace recognition model input and output shapes."""

from deepface import DeepFace


MODELS = {
    "Facenet512": 512,
    "VGG-Face": 4096,
}


def main():
    for model_name, expected_dimension in MODELS.items():
        print(f"\nModel: {model_name}")

        model = DeepFace.build_model(model_name)

        input_shape = model.input_shape
        output_shape = model.output_shape

        print(f"Input shape: {input_shape}")
        print(f"Output shape: {output_shape}")

        actual_dimension = (
            output_shape[-1]
            if isinstance(output_shape, (tuple, list))
            else output_shape
        )

        if actual_dimension != expected_dimension:
            raise ValueError(
                f"{model_name}: expected embedding dimension "
                f"{expected_dimension}, got {actual_dimension}."
            )

        print(f"Embedding dimension: {actual_dimension} — PASS")


if __name__ == "__main__":
    main()
