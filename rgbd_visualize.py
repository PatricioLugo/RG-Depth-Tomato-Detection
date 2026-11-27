'''
Oak-D Pro visualization (depthalign)
'''

import asyncio
import cv2
import depthai as dai
from aiohttp import web

# Configuration
FPS = 30.0
RGB_SIZE = (1280, 720)
MONO_SIZE = (640, 400)

# DepthAi pipeline
pipeline = dai.Pipeline()

# Cameras
camRgb = pipeline.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_A)
left = pipeline.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_B)
right = pipeline.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_C)

# Stereo depth and sync
stereo = pipeline.create(dai.node.StereoDepth)
sync = pipeline.create(dai.node.Sync)
stereo.setExtendedDisparity(True)

# Cameras outputs
rgbOut = camRgb.requestOutput(size=RGB_SIZE, fps=FPS, enableUndistortion=True)
leftOut = left.requestOutput(size=MONO_SIZE, fps=FPS)
rightOut = right.requestOutput(size=MONO_SIZE, fps=FPS)

# Linking
rgbOut.link(sync.inputs["rgb"])
leftOut.link(stereo.left)
rightOut.link(stereo.right)

# Depth align (specific to RV2)
stereo.depth.link(sync.inputs["depth_aligned"])
rgbOut.link(stereo.inputAlignTo)

# frame config
rgbWeight = 0.5
depthWeight = 0.5
current_frame = None
rgb_frame = None


# synched queue output
queue = sync.out.createOutputQueue()

async def mjpeg_handler(request):
    response = web.StreamResponse(
        status=200,
        headers={
            "Content-Type": "multipart/x-mixed-replace; boundary=frame",
            "Cache-Control": "no-cache",
        },
    )
    await response.prepare(request)
    while True:
        if current_frame is not None:
            encoded, buffer = cv2.imencode(".jpg", current_frame, [cv2.IMWRITE_JPEG_QUALITY, 70])
            if encoded:
                frame_bytes = buffer.tobytes()
                await response.write(
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n"
                )
        await asyncio.sleep(1 / FPS)
    return response

async def capture_loop(queue):
    global current_frame
    while True:
        
        messageGroup = await asyncio.to_thread(queue.get)
        frameRgb = messageGroup["rgb"]
        frameDepth = messageGroup["depth_aligned"]

        # Convert to CV2 array
        cvFrame = frameRgb.getCvFrame()

        # Colorize depth
        alignedDepthColorized = dai.utility.colorizeDepthFrame(frameDepth).getCvFrame()

        # Blend rgb & depth
        blended = cv2.addWeighted(cvFrame, rgbWeight, alignedDepthColorized, depthWeight, 0)
        current_frame = blended

async def main():
    with pipeline:
        pipeline.start()

        asyncio.create_task(capture_loop(queue))

        app = web.Application()
        app.router.add_get("/", mjpeg_handler)
        #app.router.add_get("/", rgb_handler)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "0.0.0.0", 8080)
        await site.start()
        print("Server running at http://0.0.0.0:8080")

        while True:
            await asyncio.sleep(3600)

if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("Stopping")