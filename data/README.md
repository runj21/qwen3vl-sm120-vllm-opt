# Local evaluation data (not distributed)

Keep private images and annotation manifests in this directory. Only this note is tracked. The archived results used a specific set of 20 cold frames; your substitute data tests the protocol, not reproduction of the same scores.

Supply your own permitted 1280×720 JPEG originals and a JSON manifest. The runner checks the image SHA-256, resizes to 640×360 using INTER_AREA and encodes JPEG quality 88. Example manifest (replace the file and hash):

    {"frames":[{"task_id":1,"filename":"frame01.jpg","width":1280,"height":720,"sha256":"<64 lowercase hex digits>","counts":{"obstacles":1,"grilles":0},"status":"ready","boxes":[{"category":"obstacles","xyxy_px":[100,120,300,250]}]}]}

Boxes are in original pixel coordinates. Images with incomplete box annotations must have a status other than "ready"; they are excluded from localization scoring. An annotated negative can be "ready" with no boxes. Model output is not ground truth. Do not use this evaluation alone to authorize robot motion or adhesion.
