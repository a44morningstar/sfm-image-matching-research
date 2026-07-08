import sys

sys.path.insert(
    0,
    r"C:\DIM_uv_project\deep-image-matching\src"
)
import deep_image_matching as dim

params = {
    "dir": r"C:\DIM_uv_project\bear",
    "pipeline":  "gim_dkm_extractor+gim_dkm_matcher",
    "strategy": "sequential",
    "overlap": 10,
    "quality": "high",
    "upright": False,
    "tiling": "none",
    "openmvg": None,
}
config = dim.Config(params)
imgs_dir = config.general["image_dir"]
output_dir = config.general["output_dir"]

matcher = dim.ImageMatcher(config)
feature_path, match_path = matcher.run()

# First remove existing database if it exists
database_path = output_dir / "database.db"
if database_path.exists():
    database_path.unlink()

# Export to COLMAP format
dim.io.export_to_colmap(
    img_dir=imgs_dir,
    feature_path=feature_path,
    match_path=match_path,
    database_path=database_path,
    camera_config_path=config.general["camera_options"],
)

gui_options = {
    # Общие
    "init_num_trials": 500,    
    "min_num_matches": 30,    
    "multiple_models": False,     
    "max_num_models": 1,
    "min_model_size": 20,   
    "num_threads": -1,
    "extract_colors": True,
    
    # BA
    "ba_local_max_num_iterations": 50,    
    "ba_global_max_num_iterations": 100,  
    "ba_refine_focal_length": True,
    "ba_global_frames_freq": 200,      
    "ba_global_points_freq": 100000,   
    
    # Триангуляция
    "triangulation": {
        "max_transitivity": 5,      
        "min_angle": 1.0,     
        "create_max_angle_error": 1.0,   
        "continue_max_angle_error": 1.0,  
        "complete_max_reproj_error": 2.0,  
        "merge_max_reproj_error": 2.0,    
        "complete_max_transitivity": 2,    
        "ignore_two_view_tracks": True,
        "re_max_angle_error": 2.0,
        "re_min_ratio": 0.3,
        "re_max_trials": 2
    }
}

model = dim.reconstruction.incremental_reconstruction(
    database_path=output_dir / "database.db",
    image_dir=imgs_dir,
    sfm_dir=output_dir / "reconstruction",
    reconstruction_options=gui_options,
    refine_intrinsics=True,
    ignore_two_view_tracks=True,
    filter_min_tri_angle=2.0,  
    export_ply=True,
    export_text=True,
    export_bundler=False,
)
