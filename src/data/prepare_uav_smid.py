from pathlib import Path
import xml.etree.ElementTree as ET
import shutil



ROOT = Path(__file__).resolve().parents[2]

SOURCE = ROOT / "data/raw/UAV_SMID"
DEST = ROOT / "data/processed/AOD4"

# Map the original dataset's split names to the destination split names
SPLIT_MAPPING = {
    "train": "train",
    "val": "val",
}

# Map source class names to the unified class IDs used throughout the project

CLASS_MAPPING = {
    "aeroplane": 0,
    "airplane": 0,
    "bird": 1,
    "drone": 2,
    "helicopter": 3,
}

# Image formats supported 
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


def convert_box(box, width, height):
    """
    Convert a Pascal VOC bounding box into normalised YOLO format.

    """


    xmin = float(box.findtext("xmin"))
    ymin = float(box.findtext("ymin"))
    xmax = float(box.findtext("xmax"))
    ymax = float(box.findtext("ymax"))

    xmin = max(0, min(xmin, width))
    xmax = max(0, min(xmax, width))
    ymin = max(0, min(ymin, height))
    ymax = max(0, min(ymax, height))

    # Reject boxes with zero or negative width/height.
    if xmax <= xmin or ymax <= ymin:
        raise ValueError(f"Invalid bounding box: {xmin}, {ymin}, {xmax}, {ymax}")

    # Calculate the centre coordinates and dimensions in pixels,
    # then normalise them by the corresponding image dimensions.
    x_center = ((xmin + xmax) / 2) / width
    y_center = ((ymin + ymax) / 2) / height
    box_width = (xmax - xmin) / width
    box_height = (ymax - ymin) / height

    return x_center, y_center, box_width, box_height


def process_split(source_split, destination_split):
    """
    Convert one dataset split from Pascal VOC XML annotations
    into YOLO text annotations and copy the corresponding images.
    """

    # Locate the images and XML annotations for the current source split
    image_dir = SOURCE / source_split / "images"
    annotation_dir = SOURCE / source_split / "annotations"

    # Define or create the corresponding output directories.
    output_images = DEST / "images" / destination_split
    output_labels = DEST / "labels" / destination_split

    output_images.mkdir(parents=True, exist_ok=True)
    output_labels.mkdir(parents=True, exist_ok=True)

    # Track the number of successfully processed images and annotations.
    images_processed = 0
    objects_processed = 0

    # Process images in sorted order for deterministic execution.
    for image_path in sorted(image_dir.iterdir()):

        # Skip files that are not supported image formats.
        if image_path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue

        
        xml_path = annotation_dir / f"{image_path.stem}.xml"

        if not xml_path.exists():
            raise FileNotFoundError(f"Missing annotation: {xml_path}")

        # Prefix filenames to avoid collisions with images originating
        # from other datasets, such as AOD4.
        output_stem = f"uav_smid_{image_path.stem}"

        # Construct the destination paths for the image and YOLO labels
        output_image = output_images / f"{output_stem}{image_path.suffix.lower()}"
        output_label = output_labels / f"{output_stem}.txt"

        # Avoid silently overwriting files from previous conversion runs.
        if output_image.exists() or output_label.exists():
            raise FileExistsError(f"Output already exists: {output_stem}")

        # Parse the Pascal VOC XML annotation
        root = ET.parse(xml_path).getroot()


        width = int(root.findtext("size/width"))
        height = int(root.findtext("size/height"))

        if width <= 0 or height <= 0:
            raise ValueError(f"Invalid image dimensions: {xml_path}")

        # Accumulate the converted annotations for the current image.
        annotations = []

        # Process each annotated object in the XML file.
        for obj in root.findall("object"):

            # Extract the source class name.
            class_name = obj.findtext("name")

            # Exclude bomb annotations because this project only
            # considers airplanes, birds, drones, and helicopters.
            if class_name == "bomb":
                continue


            if class_name not in CLASS_MAPPING:
                raise ValueError(f"Unknown class '{class_name}' in {xml_path}")


            box = obj.find("bndbox")
            if box is None:
                raise ValueError(f"Missing bounding box in {xml_path}")
            
            class_id = CLASS_MAPPING[class_name]

            # Convert the Pascal VOC bounding box to normalised YOLO format.
            x, y, w, h = convert_box(box, width, height)

            annotations.append(
                f"{class_id} {x:.6f} {y:.6f} {w:.6f} {h:.6f}"
            )

        # Copy the original image without modifying its contents.
        shutil.copy2(image_path, output_image)

        # Write all annotations to a YOLO text file.
        # If the image contains no retained objects, an empty label file
        # is created, representing a background image.
        output_label.write_text("\n".join(annotations) + ("\n" if annotations else ""))


        images_processed += 1
        objects_processed += len(annotations)

    # Print a summary
    print(
        f"{source_split} -> {destination_split}: "
        f"{images_processed} images, {objects_processed} objects"
    )


def main():
    """Convert all splits specified in SPLIT_MAPPING."""

    for source_split, destination_split in SPLIT_MAPPING.items():
        process_split(source_split, destination_split)

    print("\nUAV_SMID conversion complete.")


if __name__ == "__main__":
    # Execute the conversion when this script is run directly
    # or through python -m src.data.prepare_uav_smid.
    main()
