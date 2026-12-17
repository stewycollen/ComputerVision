/* Camera helpers shared by the student attendance page and the student portal.
 *
 * Browsers only expose getUserMedia on secure origins (HTTPS or localhost),
 * and the exact error differs per browser. These helpers turn the raw DOM
 * exceptions into instructions a user can act on.
 */
(function (global) {
  'use strict';

  function secureContextHint() {
    var host = global.location.hostname;
    var local = host === 'localhost' || host === '127.0.0.1' || host === '[::1]';
    var hint = 'Camera access requires a secure page. Open the app at http://localhost:8000 or http://127.0.0.1:8000, or serve it over HTTPS.';
    if (!local) {
      hint += ' You are currently on ' + global.location.origin + ', which is not treated as secure.';
    }
    return hint;
  }

  function supportProblem() {
    if (!global.isSecureContext) return secureContextHint();
    if (!global.navigator.mediaDevices || typeof global.navigator.mediaDevices.getUserMedia !== 'function') {
      return 'This browser cannot access cameras. Please use a recent version of Chrome, Edge, or Firefox.';
    }
    return '';
  }

  function describeCameraError(err) {
    var name = (err && err.name) || '';
    switch (name) {
      case 'NotAllowedError':
      case 'PermissionDeniedError':
        return 'Camera permission was blocked. Click the camera icon in the address bar, allow access, then try again.';
      case 'NotFoundError':
      case 'DevicesNotFoundError':
        return 'No camera was detected. Connect or enable a webcam. If you are using a virtual machine (VirtualBox/VMware), enable webcam passthrough in the VM settings, then restart the browser.';
      case 'NotReadableError':
      case 'TrackStartError':
        return 'The camera is busy or unavailable. Close any other apps using it (Zoom, Teams, Camera, etc.) and try again.';
      case 'OverconstrainedError':
      case 'ConstraintNotSatisfiedError':
        return 'The camera could not satisfy the requested settings. Try again, or use a different camera.';
      case 'SecurityError':
        return secureContextHint();
      case 'AbortError':
        return 'Camera access was aborted. Please try again.';
      default:
        return 'Could not access the camera' + (err && err.message ? ': ' + err.message : '.');
    }
  }

  async function openCameraStream() {
    var problem = supportProblem();
    if (problem) throw new Error(problem);

    var constraints = [
      { video: { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: 'user' }, audio: false },
      { video: true, audio: false }
    ];

    var lastError = null;
    for (var i = 0; i < constraints.length; i += 1) {
      try {
        return await global.navigator.mediaDevices.getUserMedia(constraints[i]);
      } catch (err) {
        lastError = err;
        var constraintError = err && (
          err.name === 'OverconstrainedError' ||
          err.name === 'ConstraintNotSatisfiedError'
        );
        if (!constraintError || i === constraints.length - 1) break;
      }
    }
    throw new Error(describeCameraError(lastError));
  }

  async function listCameras() {
    if (!global.navigator.mediaDevices || typeof global.navigator.mediaDevices.enumerateDevices !== 'function') {
      return [];
    }
    try {
      var devices = await global.navigator.mediaDevices.enumerateDevices();
      return devices.filter(function (device) { return device.kind === 'videoinput'; });
    } catch (err) {
      return [];
    }
  }

  global.openCameraStream = openCameraStream;
  global.describeCameraError = describeCameraError;
  global.listCameras = listCameras;
})(window);
