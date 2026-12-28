// ratspeak-lora: Ratspeak Core's screens inside Ratspeak's window.
// This page runs in an iframe of the messenger; it borrows the messenger's
// Tauri bridge, keeps its browser storage apart, and turns Core's own window
// commands into what makes sense inside the messenger.
(function() {
    'use strict';
    var parentWindow = window.parent;
    var inFrame = parentWindow && parentWindow !== window;

    function store(backing, prefix) {
        var fallback = {};
        function real() { try { return backing(); } catch (_) { return null; } }
        return {
            getItem: function(key) {
                var s = real();
                if (!s) return Object.prototype.hasOwnProperty.call(fallback, key) ? fallback[key] : null;
                return s.getItem(prefix + key);
            },
            setItem: function(key, value) {
                var s = real();
                if (!s) { fallback[key] = String(value); return; }
                s.setItem(prefix + key, String(value));
            },
            removeItem: function(key) {
                var s = real();
                if (!s) { delete fallback[key]; return; }
                s.removeItem(prefix + key);
            },
            clear: function() {
                var s = real();
                if (!s) { fallback = {}; return; }
                for (var i = s.length - 1; i >= 0; i--) {
                    var k = s.key(i);
                    if (k && k.indexOf(prefix) === 0) s.removeItem(k);
                }
            },
            key: function(index) {
                var s = real();
                if (!s) return Object.keys(fallback)[index] || null;
                var mine = [];
                for (var i = 0; i < s.length; i++) {
                    var k = s.key(i);
                    if (k && k.indexOf(prefix) === 0) mine.push(k.slice(prefix.length));
                }
                return mine[index] || null;
            },
            get length() {
                var s = real();
                if (!s) return Object.keys(fallback).length;
                var n = 0;
                for (var i = 0; i < s.length; i++) { var k = s.key(i); if (k && k.indexOf(prefix) === 0) n++; }
                return n;
            }
        };
    }
    window.RS_LORA_LOCAL = store(function() { return window.localStorage; }, 'core:');
    window.RS_LORA_SESSION = store(function() { return window.sessionStorage; }, 'core:');

    if (!inFrame) return;

    function hidePanel() {
        try { if (parentWindow.RS && parentWindow.RS.hideNetworkPanel) parentWindow.RS.hideNetworkPanel(); } catch (_) {}
        return Promise.resolve({});
    }
    function unsupported() {
        var error = new Error('Not available inside Ratspeak');
        error.code = 'unsupported';
        return Promise.reject(error);
    }
    // Core's own window commands, as they read inside Ratspeak.
    var mapped = {
        quit_app: hidePanel,
        hide_window: hidePanel,
        open_ratspeak: hidePanel,
        host_stop: function() { return Promise.resolve({}); },
        take_app_route: function() { return Promise.resolve(null); },
        set_window_decorations: function() { return Promise.resolve({}); },
        set_native_theme: function() { return Promise.resolve({}); },
        close_behavior: unsupported,
        set_close_behavior: unsupported,
        copy_secret: unsupported,
        save_file: unsupported,
        haptic: function() { return Promise.resolve({}); },
        request_alert_permission: function() { return Promise.resolve({ granted: true }); },
        alert_permission_state: function() { return Promise.resolve({ granted: true }); },
        ratspeak_handover: unsupported,
        profile_has_identity: unsupported,
        bring_ratspeak_data: unsupported,
        ratspeak_start_fresh: unsupported,
        open_login_items: unsupported
    };
    var renamed = { host_start: 'core_turn_on', host_restart: 'core_turn_on' };

    function bridge() {
        var real = parentWindow.__TAURI_INTERNALS__;
        if (!real || typeof real.invoke !== 'function') return false;
        var internals = Object.create(real);
        // Tauri's own properties are read-only: define, never assign.
        Object.defineProperty(internals, 'invoke', {
            configurable: true,
            writable: true,
            value: function(cmd, args, options) {
                if (Object.prototype.hasOwnProperty.call(mapped, cmd)) return mapped[cmd](args);
                if (Object.prototype.hasOwnProperty.call(renamed, cmd)) cmd = renamed[cmd];
                return real.invoke(cmd, args, options);
            }
        });
        function put(name, value) {
            try {
                Object.defineProperty(window, name, { configurable: true, writable: true, value: value });
            } catch (_) {
                try { window[name] = value; } catch (__) {}
            }
        }
        put('__TAURI_INTERNALS__', internals);
        if (parentWindow.__TAURI__) put('__TAURI__', parentWindow.__TAURI__);
        if (parentWindow.__TAURI_OS_PLUGIN_INTERNALS__) put('__TAURI_OS_PLUGIN_INTERNALS__', parentWindow.__TAURI_OS_PLUGIN_INTERNALS__);
        return window.__TAURI_INTERNALS__ === internals;
    }
    if (!bridge()) {
        var tries = 0;
        var timer = setInterval(function() {
            if (bridge() || ++tries > 100) clearInterval(timer);
        }, 20);
    }
    // Escape returns to the messenger when nothing in Core claims it.
    document.addEventListener('keydown', function(event) {
        if (event.key === 'Escape' && !event.defaultPrevented && !document.querySelector('dialog[open], .ui-modal.is-open')) hidePanel();
    });
})();
