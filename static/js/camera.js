class CameraManager {
    constructor(videoElement, canvasElement, guideElement, countdownElement) {
        this.video = videoElement;
        this.canvas = canvasElement;
        this.ctx = this.canvas.getContext("2d");
        this.guide = guideElement;
        this.countdownEl = countdownElement;
        this.stream = null;
        this.isCapturing = false;
        this.capturedImages = [];
        this.onCapture = null;
        this.autoCaptureEnabled = true;
        this.faceDetectionInterval = null;
        this.countdownTimer = null;
    }

    async start() {
        try {
            this.stream = await navigator.mediaDevices.getUserMedia({
                video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: "user" }
            });
            this.video.srcObject = this.stream;
            await this.video.play();
            this.canvas.width = this.video.videoWidth;
            this.canvas.height = this.video.videoHeight;
            this.startFaceDetection();
            return true;
        } catch (err) {
            console.error("Camera error:", err);
            return false;
        }
    }

    stop() {
        if (this.stream) {
            this.stream.getTracks().forEach(t => t.stop());
            this.stream = null;
        }
        this.stopFaceDetection();
        if (this.countdownTimer) {
            clearTimeout(this.countdownTimer);
            this.countdownTimer = null;
        }
    }

    startFaceDetection() {
        this.stopFaceDetection();
        this.faceDetectionInterval = setInterval(() => this.detectFace(), 200);
    }

    stopFaceDetection() {
        if (this.faceDetectionInterval) {
            clearInterval(this.faceDetectionInterval);
            this.faceDetectionInterval = null;
        }
    }

    detectFace() {
        if (this.isCapturing || !this.autoCaptureEnabled) return;

        this.ctx.drawImage(this.video, 0, 0, this.canvas.width, this.canvas.height);
        const imageData = this.ctx.getImageData(0, 0, this.canvas.width, this.canvas.height);
        const data = imageData.data;

        const centerX = this.canvas.width / 2;
        const centerY = this.canvas.height / 2;
        const radius = 100;

        let skinPixels = 0;
        let totalPixels = 0;

        for (let y = centerY - radius; y < centerY + radius; y += 4) {
            for (let x = centerX - radius; x < centerX + radius; x += 4) {
                const dx = x - centerX;
                const dy = y - centerY;
                if (dx * dx + dy * dy > radius * radius) continue;

                const i = (y * this.canvas.width + x) * 4;
                const r = data[i];
                const g = data[i + 1];
                const b = data[i + 2];

                totalPixels++;
                if (this.isSkinColor(r, g, b)) {
                    skinPixels++;
                }
            }
        }

        const skinRatio = totalPixels > 0 ? skinPixels / totalPixels : 0;

        if (skinRatio > 0.35) {
            this.guide.classList.add("detected");
            this.startAutoCapture();
        } else {
            this.guide.classList.remove("detected");
            this.cancelAutoCapture();
        }
    }

    isSkinColor(r, g, b) {
        return r > 95 && g > 40 && b > 20 &&
               r > g && r > b &&
               (r - g) > 15 &&
               Math.abs(r - g) > 15 &&
               r - b > 15;
    }

    startAutoCapture() {
        if (this.countdownTimer || this.isCapturing) return;

        let count = 3;
        this.countdownEl.textContent = count;
        this.countdownEl.classList.add("visible");
        this.guide.classList.add("capturing");

        const tick = () => {
            count--;
            if (count > 0) {
                this.countdownEl.textContent = count;
                this.countdownEl.classList.remove("visible");
                void this.countdownEl.offsetWidth;
                this.countdownEl.classList.add("visible");
                this.countdownTimer = setTimeout(tick, 1000);
            } else {
                this.countdownEl.classList.remove("visible");
                this.guide.classList.remove("capturing");
                this.countdownTimer = null;
                this.capture();
            }
        };

        this.countdownTimer = setTimeout(tick, 1000);
    }

    cancelAutoCapture() {
        if (this.countdownTimer) {
            clearTimeout(this.countdownTimer);
            this.countdownTimer = null;
            this.countdownEl.classList.remove("visible");
            this.guide.classList.remove("capturing");
        }
    }

    capture() {
        if (this.isCapturing) return;
        this.isCapturing = true;
        this.stopFaceDetection();
        this.cancelAutoCapture();

        this.ctx.drawImage(this.video, 0, 0, this.canvas.width, this.canvas.height);
        const dataUrl = this.canvas.toDataURL("image/jpeg", 0.85);

        this.capturedImages.push(dataUrl);

        if (this.onCapture) {
            this.onCapture(dataUrl, this.capturedImages.length - 1);
        }

        setTimeout(() => {
            this.isCapturing = false;
            if (this.autoCaptureEnabled) {
                this.startFaceDetection();
            }
        }, 1500);
    }

    manualCapture() {
        this.isCapturing = false;
        this.capture();
    }

    reset() {
        this.capturedImages = [];
        this.isCapturing = false;
        this.cancelAutoCapture();
        this.startFaceDetection();
    }
}


function initLoginCamera() {
    const video = document.getElementById("loginVideo");
    const canvas = document.getElementById("loginCanvas");
    const guide = document.getElementById("loginGuide");
    const countdown = document.getElementById("loginCountdown");
    const statusEl = document.getElementById("loginStatus");
    const scanBtn = document.getElementById("scanBtn");

    if (!video) return null;

    const cam = new CameraManager(video, canvas, guide, countdown);

    cam.onCapture = async (dataUrl) => {
        scanBtn.disabled = true;
        scanBtn.innerHTML = '<span class="spinner"></span> Recognizing...';
        statusEl.textContent = "Analyzing face...";
        statusEl.className = "instruction";

        try {
            const resp = await fetch("/api/face_login", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ image: dataUrl })
            });
            const result = await resp.json();

            if (result.success) {
                statusEl.textContent = `Welcome, ${result.user.name}! (${result.confidence}% match)`;
                statusEl.className = "instruction success";
                setTimeout(() => {
                    window.location.href = "/";
                }, 1500);
            } else {
                statusEl.textContent = result.error || "Face not recognized";
                statusEl.className = "instruction error";
                scanBtn.disabled = false;
                scanBtn.innerHTML = "&#x1f4f7; Retry Scan";
            }
        } catch (err) {
            statusEl.textContent = "Connection error. Try again.";
            statusEl.className = "instruction error";
            scanBtn.disabled = false;
            scanBtn.innerHTML = "&#x1f4f7; Retry Scan";
        }
    };

    return cam;
}


function initRegisterCamera() {
    const video = document.getElementById("regVideo");
    const canvas = document.getElementById("regCanvas");
    const guide = document.getElementById("regGuide");
    const countdown = document.getElementById("regCountdown");
    const instructionEl = document.getElementById("regInstruction");

    if (!video) return null;

    const cam = new CameraManager(video, canvas, guide, countdown);
    const poses = ["front", "left_tilt", "right_tilt"];
    const instructions = [
        "Look straight at the camera",
        "Tilt your head slightly to the LEFT",
        "Tilt your head slightly to the RIGHT"
    ];
    let currentPose = 0;
    const capturedData = [];

    function updateProgress() {
        poses.forEach((pose, i) => {
            const thumb = document.getElementById(`pose-${pose}`);
            const label = document.getElementById(`label-${pose}`);
            if (thumb && capturedData[i]) {
                thumb.classList.add("captured");
                thumb.classList.remove("active");
                thumb.innerHTML = `<img src="${capturedData[i].dataUrl}" alt="${pose}">`;
                if (label) label.classList.add("captured");
            } else if (thumb && i === currentPose) {
                thumb.classList.add("active");
                thumb.classList.remove("captured");
                thumb.innerHTML = '<span style="font-size:1.5rem;">+</span>';
                if (label) {
                    label.classList.remove("captured");
                }
            }
        });

        if (instructionEl) {
            instructionEl.textContent = currentPose < poses.length
                ? instructions[currentPose]
                : "All poses captured! Click Register.";
        }
    }

    cam.onCapture = async (dataUrl) => {
        if (currentPose >= poses.length) return;

        instructionEl.textContent = "Processing...";
        instructionEl.className = "instruction";

        try {
            const resp = await fetch("/api/capture", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({
                    image: dataUrl,
                    pose_type: poses[currentPose],
                    user_name: document.getElementById("regName")?.value || "user"
                })
            });
            const result = await resp.json();

            if (result.success) {
                capturedData[currentPose] = {
                    dataUrl: dataUrl,
                    encoding: result.encoding,
                    photo_path: result.photo_path,
                    pose_type: poses[currentPose]
                };
                currentPose++;
                updateProgress();

                if (currentPose >= poses.length) {
                    instructionEl.textContent = "All 3 poses captured! Click Register.";
                    instructionEl.className = "instruction success";
                    cam.stop();
                    document.getElementById("startRegBtn").classList.add("hidden");
                    const regBtn = document.getElementById("registerBtn");
                    regBtn.classList.remove("hidden");
                    regBtn.disabled = false;
                } else {
                    setTimeout(() => cam.startFaceDetection(), 500);
                }
            } else {
                instructionEl.textContent = result.error || "No face detected. Try again.";
                instructionEl.className = "instruction error";
                setTimeout(() => {
                    instructionEl.className = "instruction";
                    cam.startFaceDetection();
                }, 2000);
            }
        } catch (err) {
            instructionEl.textContent = "Error processing image. Try again.";
            instructionEl.className = "instruction error";
            setTimeout(() => {
                instructionEl.className = "instruction";
                cam.startFaceDetection();
            }, 2000);
        }
    };

    cam._capturedData = capturedData;
    cam._poses = poses;
    cam._getCurrentPose = () => currentPose;
    cam._updateProgress = updateProgress;

    updateProgress();
    return cam;
}
