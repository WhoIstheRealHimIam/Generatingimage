from diffusers import StableDiffusionPipeline
import torch

pipe = StableDiffusionPipeline.from_pretrained(
    "runwayml/stable-diffusion-v1-5",
    torch_dtype= torch.float32
)

pipe = pipe.to("cpu")

def main():
    print("Local text-to-image generator (Type 'exit' to quit)")

    while True:
        prompt = input("Enter a description: \n").strip()
        if prompt.lower() == "exit":
            break

        print("Generating image...\n")
        image = pipe(prompt).images[0]
        image.show()

        if input("Save image? (yes or no)").lower() == "yes":
            name = input("Filename: ").strip() or "generated_image"
            image.save(f"{name}.png")
            print(f"File saved as {name}.png\n")


if __name__ == "__main__":
    main()

