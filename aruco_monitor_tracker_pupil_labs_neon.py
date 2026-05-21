import cv2
import numpy as np
from numpy.linalg import norm

# pip install pupil-labs-realtime-api
from pupil_labs.realtime_api.simple import discover_one_device

def load_markers(size=100, path='assets/'):
    fname_markers = ['aruco_mip_36h12_00002.png', 
                     'aruco_mip_36h12_00004.png',
                     'aruco_mip_36h12_00006.png',
                     'aruco_mip_36h12_00008.png']
    markers = []
    for f in fname_markers:
        img = cv2.imread(path+f)
        img = cv2.resize(img, (size,size))
        markers.append(img)
    return markers

def draw_markers(img, markers):
    w = img.shape[1]
    h = img.shape[0]
    s = markers[0].shape[0] # marker size
    img[  0:s,   0:s] = markers[0]
    img[  0:s, w-s:w] = markers[1]
    img[h-s:h, w-s:w] = markers[2]
    img[h-s:h,   0:s] = markers[3]
    return img
        

def map_point_to_undistorted(point, M):
    """
    Maps a single point from source coordinates to destination coordinates 
    using the perspective transformation matrix M.
    
    Parameters:
    - point: A tuple or list (x, y) representing the point in the source image.
    - M: The 3x3 perspective transformation matrix (float32).
    
    Returns:
    - A tuple (x', y') representing the mapped point in the destination image.
´    """
    # explanation for triple brackets: https://de.python-3.com/?p=67526
    pts = np.float32([[[point[0], point[1]]]])
    mapped_pts = cv2.perspectiveTransform(pts, M)
    return tuple(mapped_pts[0][0])

def get_corners(img):
    corners = []
    """
    Handles mouse clicks. 
    Draws a green square and a line connecting the 4th point to the previous one.
    If 4 points are clicked, triggers the undistortion process.
    """
    def on_click(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            # Add to list of points
            corners.append(np.float32([x, y]))
            
            color = (255, 255, 0) # Green            
            # Draw a square at the click location
            cv2.circle(img, (int(x), int(y)), 5, color, -1)
            if len(corners)>1:
                cv2.line(img, corners[-2].astype(int), corners[-1].astype(int), (0,0,255), 2)
    
    cv2.imshow('Select 4 corners (Green)', img)
    cv2.setMouseCallback('Select 4 corners (Green)', on_click, corners)

    while len(corners)<4:
        cv2.imshow('Select 4 corners (Green)', img)
        cv2.waitKey(10)

    cv2.destroyAllWindows()
    return np.float32(corners)


def get_aruco_detector():
    # Create the ArUco detector
    aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_ARUCO_MIP_36H12)
    parameters = cv2.aruco.DetectorParameters()    
    detector = cv2.aruco.ArucoDetector(aruco_dict, parameters)
    return detector

def detect_marker_midpoints(img, detector, visualize=True):
    # Detect the markers
    gray = cv2.cvtColor(img[0], cv2.COLOR_BGR2GRAY)
    corners, ids, rejected = detector.detectMarkers(gray)
    if len(corners) < 4: return []
    
    # draw all markers
    #cv2.aruco.drawDetectedMarkers(img_orig, corners, ids)
    
    # filter for the valid markers for monitor tracking
    # horrible inefficient code. TODO. better solution?
    valid_markers = [2,4,6,8]
    ids = list(np.squeeze(ids))
    idx = [ids.index(i) for i in valid_markers if i in ids]
    valid_corners = [corners[i] for i in idx] 
    
    #calc the midpoints of the markers
    marker_midpoints = list(map(lambda a: np.mean(a, axis=1), valid_corners)) # calc midpoint of a marker (average of the corner vectors)
    marker_midpoints = np.int32(np.round(marker_midpoints)) # convert to int
    marker_midpoints = list(map(np.squeeze, marker_midpoints)) # remove empty dimensions
    
    # visualize
    if visualize:
        cv2.polylines(img[0], [np.array(marker_midpoints)], isClosed=True, color=(255,0,255), thickness=2)
        for p in marker_midpoints:
            cv2.circle(img[0], (p[0], p[1]), 5, (255,0,255),-1)   
    
    return marker_midpoints

mx = 0
my = 0
def on_mouse_move(event, x, y, flags, param):
    global mx, my
    mx = x
    my = y
    
if __name__ == '__main__':
    
    camera_id = 0 # fallback to webcam, if eyetracker not found
    marker_size = 200
    # Load image
    fname = 'group_of_people__picture_with_public_domain_license.jpg'
    img_orig = cv2.imread(fname)
    #img_orig = cv2.resize(img_orig, None, fx=0.5, fy=0.5)
    markers = load_markers(marker_size)
    img = draw_markers(img_orig, markers)
    h, w = img.shape[:2]
    
    ######## detect markers with opencv ####################
    detector = get_aruco_detector()
    marker_midpoints = detect_marker_midpoints([img], detector, visualize=False)
    cv2.imshow('img_with_markers', img)
    
    ############### pupil labs neon ################
    # Look for devices. Returns as soon as it has found the first device.
    print("Looking for the next best device...")
    device = discover_one_device(max_search_duration_seconds=10)
    if device is None:
        print("No eyetracker found.")
        #raise SystemExit(-1)
        webcam = cv2.VideoCapture(camera_id)
    
    #device.streaming_start()  # optional, if not called, stream is started on-demand    
    try:
        while cv2.waitKey(1) != 27:
            img = np.copy(img_orig)
            
            if device is not None:
                gaze = device.receive_gaze_datum()
                mx = gaze.x; my = gaze.y
                
                #bgr_pixels, gaze = device.receive_matched_scene_video_frame_and_gaze()
                frame, frame_datetime = device.receive_scene_video_frame()
            else:
                _, frame = webcam.read() 
                
            marker_midpoints = detect_marker_midpoints([frame], detector)
            cv2.imshow("scene_camera", frame)
            
            if len(marker_midpoints) == 4: 
                w2 = img_orig.shape[1]
                h2 = img_orig.shape[0]
                s  = 0.5*marker_size
                dst_pts = np.float32([
                    [s   , s   ],
                    [w2-s, s   ],
                    [w2-s, h2-s],
                    [s   , h2-s]])
    
                # 1. Calculate the Perspective Transform Matrix (3x3 Homography Matrix)
                M = cv2.getPerspectiveTransform(np.float32(marker_midpoints), dst_pts)
                
                # Undistort
                #img_undistorted = cv2.warpPerspective(frame, M, (int(w2), int(h2)))
                #cv2.imshow("undistorted",img_undistorted)            

                # map gaze / mouse pos in webcam image to monitor                
                # explanation for triple brackets: https://de.python-3.com/?p=67526
                pts = np.float32([[[mx, my]]])
                mapped_pts = cv2.perspectiveTransform(pts, M) 
                #cv2.circle(img, (mapped_pts[0][0], mapped_pts[0][1]), 9, (255,255,0), 3)
                #sx = (w-marker_size) / w
                #sy = (h-marker_size) / h
                ggx = int(mapped_pts[0][0][0])
                ggy = int(mapped_pts[0][0][1])
                cv2.circle(img, (ggx, ggy), 9, (255,255,0), 3)
                img = draw_markers(img, markers)
                cv2.imshow("img_with_markers",img)
                
                
                        
    except KeyboardInterrupt:
        pass
    finally:
        print("Stopping...")
        device.streaming_stop()  # optional, if not called, stream is stopped on close
        device.close()  # explicitly stop auto-update
    
    raise SystemExit(1)
    ########################################## 
    
    #cv2.waitKey(0)
    #cv2.destroyAllWindows()    
    
    camera_id = 0
    #camera_id = int(input("enter camera id (0..5):"))
    
    cv2.namedWindow('webcam')
    cv2.setMouseCallback("webcam", on_mouse_move)

    try:
        webcam = cv2.VideoCapture(camera_id)    
        while cv2.waitKey(10) != 27:
            _, img_webcam = webcam.read()
            marker_midpoints = detect_marker_midpoints([img_webcam], detector)
            
            img = np.copy(img_orig)
            cv2.circle(img_webcam, (mx, my), 17, (255,0,255), 3)
            cv2.imshow("webcam",img_webcam)
            
            
            
            if len(marker_midpoints) == 4: 
                w2 = img_orig.shape[1]
                h2 = img_orig.shape[0]
                s  = 0.5*marker_size
                dst_pts = np.float32([
                    [s   , s   ],
                    [w2-s, s   ],
                    [w2-s, h2-s],
                    [s   , h2-s]])
    
                # 1. Calculate the Perspective Transform Matrix (3x3 Homography Matrix)
                M = cv2.getPerspectiveTransform(np.float32(marker_midpoints), dst_pts)
                # Undistort
                img_undistorted = cv2.warpPerspective(img_webcam, M, (int(w2), int(h2)))

                # map gaze / mouse pos in webcam image to monitor                
                # explanation for triple brackets: https://de.python-3.com/?p=67526
                pts = np.float32([[[mx, my]]])
                mapped_pts = cv2.perspectiveTransform(pts, M) 
                #cv2.circle(img, (mapped_pts[0][0], mapped_pts[0][1]), 9, (255,255,0), 3)
                #sx = (w-marker_size) / w
                #sy = (h-marker_size) / h
                ggx = int(mapped_pts[0][0][0])
                ggy = int(mapped_pts[0][0][1])
                cv2.circle(img, (ggx, ggy), 9, (255,255,0), 3)
                cv2.imshow("img_with_markers",img)
                
                cv2.imshow("undistorted",img_undistorted)
            
    except Exception as e:
        print(e)        
    finally:
        webcam.release()
        cv2.destroyAllWindows()
    
                                     
    

        
    # Get corners
    # corners is a list of 4 points
    src_pts = get_corners(img)

    # estimate average destination size
    w2 = 0.5*(norm(src_pts[0,:] - src_pts[1,:]) + norm(src_pts[2,:] - src_pts[3,:]))
    h2 = 0.5*(norm(src_pts[1,:] - src_pts[2,:]) + norm(src_pts[3,:] - src_pts[0,:]))

    # create array containing the destination corners:
    dst_pts = np.float32([
        [0 , 0 ],
        [w2, 0 ],
        [w2, h2],
        [0 , h2]])
            
    # 1. Calculate the Perspective Transform Matrix (3x3 Homography Matrix)
    M = cv2.getPerspectiveTransform(src_pts, dst_pts)
        
    # Undistort
    img_undistorted = cv2.warpPerspective(img_orig, M, (int(w2), int(h2)))

    cv2.imshow("Original Distorted Image", img_orig)
    cv2.setMouseCallback("Original Distorted Image", on_mouse_move)
                
    # Display results
    while cv2.waitKey(20) != 27:
        img_undistorted2 = np.copy(img_undistorted)
        (x_out, y_out) = map_point_to_undistorted((mx, my), M)
        cv2.circle(img_undistorted2, (int(x_out), int(y_out)), 5, (255, 0, 255))
        cv2.imshow("Original Distorted Image", img)
        cv2.imshow("Undistorted Image", img_undistorted2)
        #print("(x,y)=", x_out, y_out)
    
    cv2.destroyAllWindows()
        
