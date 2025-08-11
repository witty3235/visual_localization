import logging
import argparse
from pathlib import Path
from pprint import pprint

from svl.keypoint_pipeline.detection_and_description import SuperPointAlgorithm
from svl.keypoint_pipeline.matcher import SuperGlueMatcher
from svl.keypoint_pipeline.typing import SuperGlueConfig, SuperPointConfig
from svl.localization.drone_streamer import DroneImageStreamer
from svl.localization.map_reader import SatelliteMapReader
from svl.localization.pipeline import Pipeline, PipelineConfig
from svl.localization.preprocessing import QueryProcessor
from svl.tms.data_structures import CameraModel

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description='Visual Localization Pipeline',
        epilog='Example usage: python main.py --device cpu',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument(
        '--device', choices={'cpu', 'cuda'}, default='cpu',
        help='Computation device to use (cpu or cuda)')
    parser.add_argument(
        '--map_db_path', type=str, default='data/map/',
        help='Path to the map database directory')
    parser.add_argument(
        '--drone_image_path', type=str, default='data/query/',
        help='Path to the drone images to use as queries')
    parser.add_argument(
        '--camera', type=str, default=None,
        help='Path to the camera model file')
    parser.add_argument(
        '--output_path', type=str, default='data/output',
        help='Path to the output directory for results')
    
    opt = parser.parse_args()
    print(opt)

    # logging.basicConfig(level=logging.INFO)
    format = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    logging.basicConfig(format=format, level=logging.INFO, datefmt="%H:%M:%S")
    # set to debug for more information

    # Initialize the keypoint detector
    superpoint_config = SuperPointConfig(
        device=opt.device,
        nms_radius=4,
        keypoint_threshold=0.01,
        max_keypoints=-1,
    )
    superpoint_algorithm = SuperPointAlgorithm(superpoint_config)

    # Initialize the keypoint matcher
    superglue_config = SuperGlueConfig(
        device=opt.device,
        weights="outdoor",
        sinkhorn_iterations=20,
        match_threshold=0.5,
    )
    superglue_matcher = SuperGlueMatcher(superglue_config)

    # Initialize the map reader
    map_reader = SatelliteMapReader(
        db_path=opt.map_db_path,
        resize_size=(800,),
        logger=logging.getLogger("%s.SatelliteMapReader" % __name__),  # noqa
    )
    map_reader.initialize_db()
    map_reader.setup_db()
    map_reader.resize_db_images()
    map_reader.describe_db_images(superpoint_algorithm)

    # Initialize the drone image streamer
    streamer = DroneImageStreamer(
        image_folder=opt.drone_image_path,
        has_gt=True,
        logger=logging.getLogger("%s.DroneImageStreamer" % __name__),  # noqa
    )
    print(len(streamer))

    # Initialize the query processor

    camera_model = None
    
    if opt.camera:
        # Load camera model from file if provided
        if opt.camera.endswith('.yaml') or opt.camera.endswith('.yml'):
            camera_model = CameraModel.from_yaml(opt.camera)
        elif opt.camera_model.endswith('.json'):
            camera_model = CameraModel.from_json(opt.camera)
        else:
            pprint(
                "Invalid camera model file format. "
                "Please provide a .yaml, .yml, or .json file. "
                "We will use default camera model."
            )
    
    if camera_model is None:
        # Default camera model if none provided
        camera_model = CameraModel(
            focal_length=4.5 / 1000,  # 4.5mm
            resolution_height=4056,
            resolution_width=3040,
            hfov_deg=82.9,
        )
    query_processor = QueryProcessor(
        processings=["resize"],
        camera_model=camera_model,
        satellite_resolution=None,
        size=(800,),
    )

    # Initialize the pipeline
    logger = logging.getLogger("%s.Pipeline" % __name__)  # noqa
    logger.setLevel(logging.DEBUG)
    pipeline = Pipeline(
        map_reader=map_reader,
        drone_streamer=streamer,
        detector=superpoint_algorithm,
        matcher=superglue_matcher,
        query_processor=query_processor,
        config=PipelineConfig(),
        # logger=logging.getLogger("%s.Pipeline" % __name__),  # noqa
        logger=logger,
    )

    # Prepare output path
    output_path = opt.output_path
    output_path = Path(output_path)
    output_path.mkdir(parents=True, exist_ok=True)

    # Run the pipeline and compute metrics
    preds = pipeline.run(
        output_path=output_path,
    )
    metrics = pipeline.compute_metrics(preds)
    pprint(metrics)
