/* MindGuard — Core UI interactions (mobile nav, tabs, password toggle, dropzone, confirm dialogs) */

document.addEventListener("DOMContentLoaded", () => {
  // 1. Mobile navigation toggle
  const navToggle = document.getElementById("navToggle");
  const navMenu = document.getElementById("navMenu");
  if (navToggle && navMenu) {
    navToggle.addEventListener("click", () => {
      const expanded = navToggle.getAttribute("aria-expanded") === "true";
      navToggle.setAttribute("aria-expanded", String(!expanded));
      navMenu.classList.toggle("open", !expanded);
    });
  }

  // 2. Dismissible alerts
  document.querySelectorAll("[data-dismiss-alert]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const alert = btn.closest(".alert");
      if (alert) alert.remove();
    });
  });

  // 3. Password visibility toggles
  document.querySelectorAll("[data-toggle-password]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const targetId = btn.getAttribute("data-toggle-password");
      const input = document.getElementById(targetId);
      if (!input) return;
      const isPassword = input.type === "password";
      input.type = isPassword ? "text" : "password";
      btn.textContent = isPassword ? "Hide" : "Show";
      btn.setAttribute("aria-label", isPassword ? "Hide password" : "Show password");
    });
  });

  // 4. Generic accessible tab groups
  document.querySelectorAll("[data-tab-group]").forEach((group) => {
    const groupName = group.getAttribute("data-tab-group");
    const buttons = group.querySelectorAll("[data-tab-target]");
    const panels = document.querySelectorAll(`[data-tab-panel-group="${groupName}"]`);

    buttons.forEach((btn) => {
      btn.addEventListener("click", () => {
        const target = btn.getAttribute("data-tab-target");
        buttons.forEach((b) => {
          const active = b === btn;
          b.classList.toggle("active", active);
          b.setAttribute("aria-selected", String(active));
        });
        panels.forEach((p) => {
          p.classList.toggle("active", p.getAttribute("data-tab-panel") === target);
        });
      });
    });
  });

  // 5. CSV drag-and-drop input UX
  const dropzone = document.getElementById("csvDropzone");
  const fileInput = document.getElementById("csvFileInput");
  const fileNameLabel = document.getElementById("csvFileName");

  if (dropzone && fileInput && fileNameLabel) {
    const updateLabel = (files) => {
      if (files && files.length > 0) {
        fileNameLabel.textContent = `Selected: ${files[0].name} (${(files[0].size / 1024).toFixed(1)} KB)`;
      } else {
        fileNameLabel.textContent = "";
      }
    };

    dropzone.addEventListener("click", (e) => {
      if (e.target !== fileInput) fileInput.click();
    });

    dropzone.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        fileInput.click();
      }
    });

    fileInput.addEventListener("change", () => updateLabel(fileInput.files));

    ["dragenter", "dragover"].forEach((evt) => {
      dropzone.addEventListener(evt, (e) => {
        e.preventDefault();
        dropzone.classList.add("is-dragover");
      });
    });

    ["dragleave", "drop"].forEach((evt) => {
      dropzone.addEventListener(evt, (e) => {
        e.preventDefault();
        dropzone.classList.remove("is-dragover");
      });
    });

    dropzone.addEventListener("drop", (e) => {
      const files = e.dataTransfer?.files;
      if (files && files.length > 0) {
        fileInput.files = files;
        updateLabel(files);
      }
    });
  }

  // 6. Expandable rows on CSV batch results table
  document.querySelectorAll("[data-toggle-detail]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const id = btn.getAttribute("data-toggle-detail");
      const detailRow = document.getElementById(id);
      if (!detailRow) return;
      const isOpen = detailRow.classList.toggle("open");
      btn.textContent = isOpen ? "Hide models" : "View 6 models";
      btn.setAttribute("aria-expanded", String(isOpen));
    });
  });

  // 7. Confirmation prompts for delete forms
  document.querySelectorAll("form[data-confirm]").forEach((form) => {
    form.addEventListener("submit", (e) => {
      const message = form.getAttribute("data-confirm") || "Are you sure?";
      if (!window.confirm(message)) {
        e.preventDefault();
      }
    });
  });

  // 8. Clear loading indicator guard on assessment form submit
  const assessForm = document.getElementById("individualAssessForm");
  if (assessForm) {
    assessForm.addEventListener("submit", () => {
      const submitBtn = document.getElementById("assessSubmitBtn");
      if (submitBtn) {
        submitBtn.disabled = true;
        submitBtn.textContent = "Running 6 models...";
      }
    });
  }
});
