"""sign_robot: road sign recognition and sign-driven robot behaviour (ROS 2 Humble).

Modules:
    preprocess       – image preprocessing shared by training and inference
    behaviour_logic  – pure-Python behaviour state machine (no ROS imports)
    camera_node      – publishes webcam / stream frames on /image_raw
    sign_detector    – classifies frames, votes, publishes /sign_detection
    behaviour_node   – turns detections into /cmd_vel and /robot_state
"""
