(function () {
  "use strict";

  function clampTime(t, duration) {
    var value = Number(t) || 0;
    if (value < 0) value = 0;
    if (isFinite(duration) && duration > 0 && value > duration) value = duration;
    return value;
  }

  function syncPlayer(source, target) {
    if (!source || !target || source === target) return;
    var t = source.currentTime;
    target.currentTime = clampTime(t, target.duration);
  }

  function mediaUrl(path) {
    return "/ui/media?path=" + encodeURIComponent(path);
  }

  function initCompare(project, left, right) {
    var leftVideo = document.getElementById("left-player");
    var rightVideo = document.getElementById("right-player");
    var wipe = document.getElementById("wipe");
    var stage = document.getElementById("compare-stage");
    if (!leftVideo || !rightVideo) return;
    fetch("/ui/api/compare?project=" + encodeURIComponent(project) + "&left=" + encodeURIComponent(left) + "&right=" + encodeURIComponent(right))
      .then(function (r) { return r.json(); })
      .then(function (data) {
        if (data.left && data.left.render_path) leftVideo.src = mediaUrl(data.left.render_path);
        if (data.right && data.right.render_path) rightVideo.src = mediaUrl(data.right.render_path);
        if (wipe) {
          wipe.min = "0";
          wipe.max = "100";
          wipe.value = "50";
        }
        if (stage) {
          stage.style.setProperty("--wipe", (wipe ? wipe.value : 50) + "%");
        }
      });
    [leftVideo, rightVideo].forEach(function (player) {
      var other = player === leftVideo ? rightVideo : leftVideo;
      player.addEventListener("play", function () {
        syncPlayer(player, other);
        if (other.paused) other.play();
      });
      player.addEventListener("pause", function () {
        syncPlayer(player, other);
        if (!other.paused) other.pause();
      });
      player.addEventListener("seeked", function () {
        syncPlayer(player, other);
      });
      player.addEventListener("timeupdate", function () {
        syncPlayer(player, other);
      });
    });
    if (wipe) {
      wipe.addEventListener("input", function () {
        var pct = Number(wipe.value) || 0;
        wipe.setAttribute("aria-valuetext", pct + "%");
        if (stage) stage.style.setProperty("--wipe", pct + "%");
        if (rightVideo.style) rightVideo.style.clipPath = "inset(0 0 0 " + pct + "%)";
      });
    }
    return { leftVideo: leftVideo, rightVideo: rightVideo, wipe: wipe, syncPlayer: syncPlayer, clampTime: clampTime };
  }

  window.CutDeskCompare = { initCompare: initCompare, clampTime: clampTime, syncPlayer: syncPlayer, mediaUrl: mediaUrl };
})();
