/* ══════════════════════════════════════════════════════════════
   HAPLO 3D DOUBLE HELIX ENGINE (Three.js r14x/r15x UMD compatible)
   Supports:
   - mode: "stage" (pinned 4-beat Catmull-Rom scroll flight on /hospital-site)
   - mode: "ambient" (gentle idle rotation behind frosted chat shell on /)
   Respects prefers-reduced-motion, DPR cap, small-screen downscaling,
   and pauses rendering when tab is hidden or stage is offscreen.
   ══════════════════════════════════════════════════════════════ */
(function () {
  "use strict";

  var clamp = function (v, a, b) {
    return v < a ? a : v > b ? b : v;
  };
  var smooth = function (t) {
    t = clamp(t, 0, 1);
    return t * t * t * (t * (t * 6 - 15) + 10);
  };

  function createHelixEngine(opts) {
    opts = opts || {};
    var mode = opts.mode || "stage";
    var canvas = document.getElementById(opts.canvasId || "gl");
    var onStep = typeof opts.onStep === "function" ? opts.onStep : function () {};
    var reduced = Boolean(opts.reduced);

    var GL = {
      ready: false,
      blur: 0,
      blurTarget: 0,
      spinIdle: 0,
      mouseX: 0,
      mouseY: 0,
      prog: 0,
      paused: false,
    };

    var hasTHREE = typeof window.THREE !== "undefined";
    if (!hasTHREE || !canvas) {
      for (var s = 0; s < 5; s++) onStep();
      return { GL: GL, setPaused: function () {}, renderNow: function () {} };
    }

    var renderer = null;
    try {
      renderer = new THREE.WebGLRenderer({
        canvas: canvas,
        antialias: window.innerWidth >= 768,
        alpha: true,
        powerPreference: "high-performance",
      });
    } catch (e) {
      for (var k = 0; k < 5; k++) onStep();
      return { GL: GL, setPaused: function () {}, renderNow: function () {} };
    }

    var isCompact = window.innerWidth < 768;
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, isCompact ? 1.5 : 2));
    renderer.setSize(window.innerWidth, window.innerHeight, false);
    renderer.setClearColor(0x000000, 0);
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = mode === "ambient" ? 0.95 : 1.15;
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    onStep(); // 1: renderer ready

    var scene = new THREE.Scene();
    scene.fog = new THREE.FogExp2(0x070f1c, 0.02);
    var camera = new THREE.PerspectiveCamera(
      38,
      window.innerWidth / Math.max(1, window.innerHeight),
      0.1,
      400
    );

    function glowTexture() {
      var c = document.createElement("canvas");
      c.width = c.height = 128;
      var g = c.getContext("2d");
      var grd = g.createRadialGradient(64, 64, 0, 64, 64, 64);
      grd.addColorStop(0, "rgba(255,255,255,1)");
      grd.addColorStop(0.12, "rgba(255,255,255,.6)");
      grd.addColorStop(0.3, "rgba(255,255,255,.22)");
      grd.addColorStop(0.6, "rgba(255,255,255,.06)");
      grd.addColorStop(1, "rgba(255,255,255,0)");
      g.fillStyle = grd;
      g.fillRect(0, 0, 128, 128);
      var t = new THREE.CanvasTexture(c);
      t.colorSpace = THREE.SRGBColorSpace;
      return t;
    }

    function buildEnv() {
      // Studio dark room: cool key top-left, warm rim right, sharp highlight slash
      var env = new THREE.Scene();
      env.background = new THREE.Color(0x02050a);
      var mk = function (col, w, h, x, y, z) {
        var m = new THREE.Mesh(
          new THREE.PlaneGeometry(w, h),
          new THREE.MeshBasicMaterial({ color: col, side: THREE.DoubleSide })
        );
        m.position.set(x, y, z);
        m.lookAt(0, 0, 0);
        env.add(m);
      };
      mk(0xcfeaff, 8, 4, -6, 6, 4);
      mk(0xffa040, 4, 8, 8, -1, 3);
      mk(0xffffff, 1.2, 10, 0, 8, -3);
      mk(0x2b6fb0, 12, 2, 0, -8, 2);
      var pm = new THREE.PMREMGenerator(renderer);
      pm.compileEquirectangularShader();
      var rt = pm.fromScene(env, 0.02);
      pm.dispose();
      return rt.texture;
    }

    scene.environment = buildEnv();
    onStep(); // 2: environment ready

    var glowMats = [];
    var glowBlue = [];

    function buildHelix() {
      var R = 3.4;
      var LEN = 120;
      var TURN = 27;
      var RUNG = isCompact ? 2.0 : 1.5;
      var tubeSegments = isCompact ? 380 : 820;
      var tubeRadial = isCompact ? 10 : 18;

      var glass = new THREE.MeshPhysicalMaterial({
        color: 0x0a1424,
        metalness: 0.5,
        roughness: 0.28,
        clearcoat: 1,
        clearcoatRoughness: 0.12,
        envMapIntensity: 2.4,
        reflectivity: 1,
      });
      var glassRung = glass.clone();
      glassRung.color = new THREE.Color(0x0c1526);

      var orange = new THREE.MeshBasicMaterial({ color: 0xffb02e, toneMapped: false });
      var orangeHot = new THREE.MeshBasicMaterial({ color: 0xffd27a, toneMapped: false });
      var cyan = new THREE.MeshBasicMaterial({
        color: 0x66d9ff,
        toneMapped: false,
        transparent: true,
        opacity: 0.95,
      });
      var glowTex = glowTexture();

      var root = new THREE.Group();
      var backbonePt = function (x, phase) {
        var th = (x / TURN) * Math.PI * 2 + phase;
        return new THREE.Vector3(x, R * Math.cos(th), R * Math.sin(th));
      };

      // Twin glass DNA backbones
      [0, Math.PI].forEach(function (phase) {
        var pts = [];
        for (var x = -LEN / 2; x <= LEN / 2; x += 0.35) pts.push(backbonePt(x, phase));
        var curve = new THREE.CatmullRomCurve3(pts);
        var geo = new THREE.TubeGeometry(curve, tubeSegments, 0.44, tubeRadial, false);
        root.add(new THREE.Mesh(geo, glass));
      });

      var ringGeo = new THREE.TorusGeometry(0.58, 0.085, 10, 32);
      var ringGeoS = new THREE.TorusGeometry(0.3, 0.06, 8, 24);
      var stripGeo = new THREE.CylinderGeometry(
        0.465,
        0.465,
        0.6,
        16,
        1,
        true,
        0,
        Math.PI * 0.38
      );
      var rungCyl = new THREE.CylinderGeometry(0.16, 0.16, 1, 10);

      // Deterministic PRNG matching Haplo visual density
      var rand = (function (s) {
        return function () {
          s = (s * 16807) % 2147483647;
          return (s - 1) / 2147483646;
        };
      })(1337);

      var addGlow = function (pos, col, size, arr) {
        var m = new THREE.SpriteMaterial({
          map: glowTex,
          color: col,
          transparent: true,
          blending: THREE.AdditiveBlending,
          depthWrite: false,
          opacity: 0.85,
          toneMapped: false,
        });
        var sp = new THREE.Sprite(m);
        sp.position.copy(pos);
        sp.scale.set(size, size, 1);
        root.add(sp);
        (arr || glowMats).push(m);
        return sp;
      };

      var i = 0;
      for (var x = -LEN / 2 + 1; x < LEN / 2 - 1; x += RUNG, i++) {
        var a = backbonePt(x, 0);
        var b = backbonePt(x, Math.PI);
        var dir = new THREE.Vector3().subVectors(b, a);
        var L = dir.length();
        dir.normalize();
        var quat = new THREE.Quaternion().setFromUnitVectors(new THREE.Vector3(0, 1, 0), dir);

        var gap = 0.28;
        var off = (rand() - 0.5) * 0.9;
        var seg = function (from, to) {
          var len = to - from;
          var m = new THREE.Mesh(rungCyl, glassRung);
          m.scale.set(1, len, 1);
          m.quaternion.copy(quat);
          m.position.copy(a).addScaledVector(dir, from + len / 2);
          root.add(m);
        };
        var cut = L / 2 + off;
        seg(0.25, cut - gap / 2);
        seg(cut + gap / 2, L - 0.25);

        if (rand() < 0.4) {
          var r = new THREE.Mesh(ringGeoS, rand() < 0.5 ? orange : orangeHot);
          r.quaternion.copy(quat);
          r.rotateX(Math.PI / 2);
          r.position.copy(a).addScaledVector(dir, cut);
          root.add(r);
          addGlow(r.position, 0xff8a1a, 2.4);
        }

        if (rand() < 0.15) {
          var r2 = new THREE.Mesh(ringGeoS, orange);
          r2.quaternion.copy(quat);
          r2.rotateX(Math.PI / 2);
          r2.position.copy(a).addScaledVector(dir, cut + 0.75);
          root.add(r2);
          addGlow(r2.position, 0xff8a1a, 1.7);
        }

        if (i % 3 === 0) {
          var onA = i % 6 === 0;
          var p = onA ? a : b;
          var ph = onA ? 0 : Math.PI;
          var tangent = new THREE.Vector3()
            .subVectors(backbonePt(x + 0.05, ph), backbonePt(x - 0.05, ph))
            .normalize();
          var rr = new THREE.Mesh(ringGeo, rand() < 0.4 ? orangeHot : orange);
          rr.quaternion.setFromUnitVectors(new THREE.Vector3(0, 0, 1), tangent);
          rr.position.copy(p).addScaledVector(tangent, (rand() - 0.5) * 0.6);
          root.add(rr);
          addGlow(rr.position, 0xff8a1a, 4.0);
        }

        if (rand() < 0.5) {
          var onB = rand() < 0.5;
          var pp = onB ? b : a;
          var phh = onB ? Math.PI : 0;
          var tg = new THREE.Vector3()
            .subVectors(backbonePt(x + 0.05, phh), backbonePt(x - 0.05, phh))
            .normalize();
          var st = new THREE.Mesh(stripGeo, cyan);
          st.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), tg);
          st.rotateY(rand() * Math.PI * 2);
          st.position.copy(pp).addScaledVector(tg, (rand() - 0.5) * 0.7);
          root.add(st);
          if (rand() < 0.5) addGlow(st.position, 0x3fbfff, 1.9, glowBlue);
        }
      }
      return root;
    }

    var helix = new THREE.Group();
    var spinGroup = new THREE.Group();
    spinGroup.add(buildHelix());
    helix.add(spinGroup);
    helix.rotation.z = -0.52;
    scene.add(helix);
    onStep(); // 3: geometry ready

    scene.add(new THREE.AmbientLight(0x22406a, 0.5));
    var key = new THREE.DirectionalLight(0xbfe4ff, 1.4);
    key.position.set(-8, 10, 12);
    scene.add(key);
    var warm = new THREE.PointLight(0xff8a2a, 30, 40, 1.6);
    warm.position.set(6, -3, 6);
    scene.add(warm);
    var cool = new THREE.PointLight(0x4fb8ff, 26, 40, 1.6);
    cool.position.set(-8, 5, 4);
    scene.add(cool);
    var rim = new THREE.DirectionalLight(0xffb060, 0.9);
    rim.position.set(10, -6, -8);
    scene.add(rim);

    // 4-beat Catmull-Rom camera choreography matching Haplo keyframes
    var V = function (x, y, z) {
      return new THREE.Vector3(x, y, z);
    };
    var KEYS = {
      hero: { pos: V(0, 0, 54), tgt: V(1.5, -1.5, 0), roll: 0, spin: 0 },
      mid1: { pos: V(-8, 4, 26), tgt: V(-3, -0.5, 0), roll: 0.5, spin: 0.9 },
      two: { pos: V(-11, 4.2, 6.5), tgt: V(-3, 0.5, -1), roll: 0.9, spin: 1.7 },
      mid2: { pos: V(-2, -7.5, 5.5), tgt: V(3, 0, -1), roll: -0.2, spin: 3.0 },
      three: { pos: V(7.5, 1.4, 4.2), tgt: V(10.5, -0.5, -0.5), roll: -0.55, spin: 3.9 },
      mid3: { pos: V(18, -8, 18), tgt: V(8, 0, 0), roll: -1.1, spin: 5.2 },
      back: { pos: V(0, 0, 54), tgt: V(1.5, -1.5, 0), roll: 0, spin: Math.PI * 2 },
    };
    var TRANS = [
      { p0: 0.02, p1: 0.24, keys: ["hero", "mid1", "two"] },
      { p0: 0.38, p1: 0.58, keys: ["two", "mid2", "three"] },
      { p0: 0.74, p1: 0.92, keys: ["three", "mid3", "back"] },
    ];
    var HOLDS = [
      ["hero", 0],
      ["two", 0.24],
      ["three", 0.58],
      ["back", 0.92],
    ];

    function catmull(p0, p1, p2, p3, t) {
      var t2 = t * t;
      var t3 = t2 * t;
      return (
        0.5 *
        (2 * p1 +
          (-p0 + p2) * t +
          (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2 +
          (-p0 + 3 * p1 - 3 * p2 + p3) * t3)
      );
    }

    function sampleKeys(keys, u, out) {
      var n = keys.length;
      var f = u * (n - 1);
      var i = Math.min(n - 2, Math.floor(f));
      var t = f - i;
      var k0 = KEYS[keys[Math.max(0, i - 1)]];
      var k1 = KEYS[keys[i]];
      var k2 = KEYS[keys[i + 1]];
      var k3 = KEYS[keys[Math.min(n - 1, i + 2)]];
      ["x", "y", "z"].forEach(function (ax) {
        out.pos[ax] = catmull(k0.pos[ax], k1.pos[ax], k2.pos[ax], k3.pos[ax], t);
        out.tgt[ax] = catmull(k0.tgt[ax], k1.tgt[ax], k2.tgt[ax], k3.tgt[ax], t);
      });
      out.roll = catmull(k0.roll, k1.roll, k2.roll, k3.roll, t);
      out.spin = catmull(k0.spin, k1.spin, k2.spin, k3.spin, t);
    }

    var CAM = { pos: V(0, 0, 54), tgt: V(1.5, -1.5, 0), roll: 0, spin: 0 };
    function evalCamera(p) {
      if (mode === "ambient") {
        CAM.pos.set(0, 0, 56);
        CAM.tgt.set(2, -1, 0);
        CAM.roll = 0;
        CAM.spin = 0;
        return;
      }
      for (var i = 0; i < TRANS.length; i++) {
        var tr = TRANS[i];
        if (p >= tr.p0 && p <= tr.p1) {
          sampleKeys(tr.keys, smooth((p - tr.p0) / (tr.p1 - tr.p0)), CAM);
          return;
        }
      }
      var k = KEYS.hero;
      for (var j = HOLDS.length - 1; j >= 0; j--) {
        if (p >= HOLDS[j][1]) {
          k = KEYS[HOLDS[j][0]];
          break;
        }
      }
      CAM.pos.copy(k.pos);
      CAM.tgt.copy(k.tgt);
      CAM.roll = k.roll;
      CAM.spin = k.spin;
    }

    var _p = new THREE.Vector3();
    var _t = new THREE.Vector3();
    var _fwd = new THREE.Vector3();
    var _q = new THREE.Quaternion();
    var lastT = 0;

    function renderFrame(force) {
      if (!GL.ready || (GL.paused && !force)) return;
      var now = performance.now() / 1000;
      var dt = Math.min(0.05, now - lastT || 0.016);
      lastT = now;

      evalCamera(GL.prog);
      if (!reduced) {
        GL.spinIdle += dt * (mode === "ambient" ? 0.045 : 0.075);
      }
      spinGroup.rotation.x = CAM.spin + GL.spinIdle;

      var sx = reduced ? 0 : GL.mouseX * 0.6;
      var sy = reduced ? 0 : -GL.mouseY * 0.4;

      helix.updateMatrixWorld();
      _p.set(CAM.pos.x + sx, CAM.pos.y + sy, CAM.pos.z);
      helix.localToWorld(_p);
      _t.copy(CAM.tgt);
      helix.localToWorld(_t);

      camera.position.copy(_p);
      camera.up.set(0, 1, 0);
      camera.lookAt(_t);

      _fwd.subVectors(_t, camera.position).normalize();
      _q.setFromAxisAngle(_fwd, CAM.roll);
      camera.quaternion.premultiply(_q);

      var pulse = reduced ? 0.85 : 0.78 + Math.sin(now * 3.1) * 0.13;
      for (var i = 0; i < glowMats.length; i++) {
        glowMats[i].opacity = reduced ? 0.8 : pulse + Math.sin(now * 4.2 + i) * 0.09;
      }
      for (var j = 0; j < glowBlue.length; j++) {
        glowBlue[j].opacity = reduced ? 0.6 : 0.55 + Math.sin(now * 3.6 + j * 1.7) * 0.2;
      }

      if (!reduced && mode !== "ambient") {
        GL.blur += (GL.blurTarget - GL.blur) * 0.12;
        renderer.domElement.style.filter =
          GL.blur > 0.15 ? "blur(" + GL.blur.toFixed(2) + "px)" : "none";
      } else {
        renderer.domElement.style.filter = "none";
      }
      renderer.render(scene, camera);
    }

    window.addEventListener("resize", function () {
      var compactNow = window.innerWidth < 768;
      renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, compactNow ? 1.5 : 2));
      renderer.setSize(window.innerWidth, window.innerHeight, false);
      camera.aspect = window.innerWidth / Math.max(1, window.innerHeight);
      camera.updateProjectionMatrix();
      if (reduced) renderFrame(true);
    });

    if (!reduced) {
      window.addEventListener(
        "mousemove",
        function (e) {
          GL.mouseX = (e.clientX / Math.max(1, window.innerWidth) - 0.5) * 2;
          GL.mouseY = (e.clientY / Math.max(1, window.innerHeight) - 0.5) * 2;
        },
        { passive: true }
      );
    }

    GL.ready = true;
    renderer.compile(scene, camera);
    onStep(); // 4: shader programs compiled
    renderFrame(true);
    onStep(); // 5: first frame drawn

    // Visibility & Viewport lifecycle guards (Section 6.5 / 11.4)
    document.addEventListener("visibilitychange", function () {
      GL.paused = document.hidden;
    });

    if ("IntersectionObserver" in window && canvas) {
      var io = new IntersectionObserver(function (entries) {
        if (entries[0]) {
          GL.paused = !entries[0].isIntersecting || document.hidden;
        }
      });
      io.observe(canvas);
    }

    // Single loop for ambient motion unless reduced motion stops ambient animation
    var rafId = null;
    if (!reduced) {
      if (typeof window.gsap !== "undefined" && opts.useGsapTicker) {
        window.gsap.ticker.add(function () {
          renderFrame(false);
        });
      } else {
        var tick = function () {
          renderFrame(false);
          rafId = requestAnimationFrame(tick);
        };
        rafId = requestAnimationFrame(tick);
      }
    }

    window.__haplo = { KEYS: KEYS, GL: GL, TRANS: TRANS };

    return {
      GL: GL,
      setPaused: function (p) {
        GL.paused = Boolean(p);
      },
      renderNow: function () {
        renderFrame(true);
      },
      destroy: function () {
        if (rafId) cancelAnimationFrame(rafId);
      },
    };
  }

  window.HaploGL = { createHelixEngine: createHelixEngine };
})();
