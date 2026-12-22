(function () {
  "use strict";

  function clipAtTime(timeline, t) {
    var result = [];
    var tracks = (timeline && timeline.edl && timeline.edl.tracks) || [];
    tracks.forEach(function (track) {
      (track.clips || []).forEach(function (clip) {
        var end = clip.at + (clip.out_point - clip.in_point);
        if (clip.at <= t && t < end) {
          result.push({ track_id: track.id, clip_id: clip.id, asset_id: clip.asset_id, at: clip.at, in_point: clip.in_point, out_point: clip.out_point });
        }
      });
    });
    return result;
  }

  function buildLanes(timeline, pxPerSecond) {
    var tracks = (timeline && timeline.edl && timeline.edl.tracks) || [];
    var lanes = [];
    tracks.forEach(function (track) {
      var lane = document.createElement("div");
      lane.className = "track-lane";
      lane.setAttribute("data-track-id", track.id);
      (track.clips || []).forEach(function (clip) {
        var block = document.createElement("div");
        block.className = "clip";
        block.setAttribute("data-clip-id", clip.id);
        block.style.left = (clip.at * pxPerSecond) + "px";
        block.style.width = ((clip.out_point - clip.in_point) * pxPerSecond) + "px";
        lane.appendChild(block);
      });
      lanes.push(lane);
    });
    return lanes;
  }

  function mediaUrl(path) {
    return "/ui/media?path=" + encodeURIComponent(path);
  }

  function initTimeline(project) {
    fetch("/ui/api/timeline?project=" + encodeURIComponent(project))
      .then(function (r) { return r.json(); })
      .then(function (data) {
        var timeline = data.timeline;
        var container = document.getElementById("timeline");
        if (container) {
          container.innerHTML = "";
          buildLanes(timeline, 40).forEach(function (lane) { container.appendChild(lane); });
        }
        var player = document.getElementById("player");
        var playhead = document.getElementById("playhead");
        if (!player) return;
        // Proxy first, fallback to render file when the proxy is absent.
        fetch(mediaUrl("proxies/" + project + ".mp4"), { method: "HEAD" })
          .then(function (r) {
            player.src = r.ok ? mediaUrl("proxies/" + project + ".mp4") : mediaUrl("renders/" + project + ".mp4");
          })
          .catch(function () { player.src = mediaUrl("renders/" + project + ".mp4"); });
        if (playhead) {
          playhead.addEventListener("input", function () {
            var t = parseFloat(playhead.value) || 0;
            var under = clipAtTime(timeline, t);
            var ids = {};
            under.forEach(function (c) { ids[c.clip_id] = true; });
            document.querySelectorAll(".clip").forEach(function (el) {
              if (ids[el.getAttribute("data-clip-id")]) el.classList.add("under-playhead");
              else el.classList.remove("under-playhead");
            });
          });
        }
      });
  }

  window.CutDeskTimeline = { clipAtTime: clipAtTime, buildLanes: buildLanes, mediaUrl: mediaUrl, initTimeline: initTimeline };
})();
