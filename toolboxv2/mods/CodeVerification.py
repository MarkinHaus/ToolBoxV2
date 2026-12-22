import secrets
import time
from dataclasses import asdict, dataclass, field
from typing import Any

from toolboxv2 import Result, get_app
from toolboxv2.utils.system.legacy_value import parse

Name = 'CodeVerification'
version = '0.0.1'
export = get_app(f"{Name}.Export").tb
closed_api_export = export(mod_name=Name, version=version, level=1, test=False)
open_api_export = export(mod_name=Name, version=version, level=0, api=True, test=False)


def _namespace(app):
    from toolboxv2 import tb_data
    return tb_data.open_store(app.id).namespace("codeverification")


@dataclass
class ConfigTemplate:
    name: str
    usage_type: str  # 'one_time' or 'timed'
    max_uses: int = 1
    valid_duration: int | None = None  # in seconds
    additional_params: dict[str, Any] = field(default_factory=dict)
    scope: str = "main"


class VerificationSystem:
    """Templates and codes of one scope in tb_data, namespace `codeverification` (§17 P1)."""

    def __init__(self, ns, scope="main"):
        """ns: tb_data Namespace (`codeverification`); scope: templates/codes group."""
        self.ns = ns
        self.scope = scope
        self.tidmp = {}
        self.templates_key = f"verification_templates_{scope}"
        self.codes_key = f"verification_codes_{scope}"
        for k, v in self.get_all_templates().items():
            if isinstance(v, dict) and 'name' in v:
                self.tidmp[v['name']] = k

    def get(self):
        return self

    def _load(self, key: str) -> dict:
        value = parse(self.ns.get_json(key))
        return value if isinstance(value, dict) else {}

    def reset_scope_templates(self):
        self.ns.set_json(self.templates_key, {})

    def add_config_template(self, template: ConfigTemplate) -> str:
        """Add a template to this scope -> its unique id."""
        template.scope = self.scope
        template_id = secrets.token_urlsafe(8)
        self.tidmp[template.name] = template_id

        def add(old):
            templates = parse(old) if isinstance(parse(old), dict) else {}
            templates[template_id] = asdict(template)
            return templates
        self.ns.update_json(self.templates_key, add)
        return template_id

    def get_all_templates(self):
        return self._load(self.templates_key)

    def generate_code(self, template_id: str) -> str:
        """New code (max 16 characters) for a template of this scope."""
        templates = self.get_all_templates()
        if template_id not in templates:
            template_id = self.tidmp.get(template_id, template_id)
        if template_id not in templates:
            raise ValueError("Invalid configuration template")
        ConfigTemplate(**templates[template_id])
        code = secrets.token_urlsafe(10)[:16]
        code_info = {'template_id': template_id, 'created_at': time.time(), 'uses_count': 0,
                     'scope': self.scope}

        def add(old):
            codes = parse(old) if isinstance(parse(old), dict) else {}
            codes[code] = code_info
            return codes
        self.ns.update_json(self.codes_key, add)
        return code

    def validate_code(self, code: str) -> dict[str, Any] | None:
        """Template info for a valid code (counts one use, atomic over processes), else None."""
        templates = self.get_all_templates()
        result = {}

        def use(old):
            codes = parse(old) if isinstance(parse(old), dict) else {}
            info = codes.get(code)
            if not isinstance(info, dict) or info.get('scope') != self.scope:
                return codes
            tid = info.get('template_id')
            if tid not in templates:
                result["value"] = templates
                return codes
            template = ConfigTemplate(**templates[tid])
            expired = (template.usage_type == 'timed' and template.valid_duration
                       and time.time() - info['created_at'] > template.valid_duration)
            if info['uses_count'] >= template.max_uses or expired:
                del codes[code]
                return codes
            info['uses_count'] += 1
            result["value"] = {'template_name': template.name, 'usage_type': template.usage_type,
                               'uses_count': info['uses_count']}
            if template.usage_type == 'one_time':
                del codes[code]
            return codes
        self.ns.update_json(self.codes_key, use)
        return result.get("value")


# Example usage function
@export(mod_name=Name, version=version, level=0, test_only=True)
def example_usage(app=None):
    # Create verification systems with different scopes
    ns = _namespace(app)
    vs_main = VerificationSystem(ns, scope="test-main")
    vs_secondary = VerificationSystem(ns, scope="test-main")
    vs_secondary2 = VerificationSystem(ns, scope="test-main2")

    # Create templates
    one_time_template = ConfigTemplate(
        name="One-time Registration",
        usage_type="one_time",
        max_uses=2
    )

    timed_template = ConfigTemplate(
        name="24-Hour Access",
        usage_type="timed",
        max_uses=99999999,
        valid_duration=24 * 60 * 60  # 24 hours
    )

    # Add templates to different scopes
    one_time_id_main = vs_main.add_config_template(one_time_template)
    timed_id_main = vs_main.add_config_template(timed_template)

    # Generate codes
    one_time_code_main = vs_main.generate_code(one_time_id_main)
    one_time_code_main2 = vs_main.generate_code(one_time_id_main)
    timed_code_main = vs_main.generate_code(timed_id_main)

    # Validate codes (demonstrating scope isolation)
    print("Main Scope Validations:")
    assert vs_main.validate_code(timed_code_main) is not None
    assert vs_main.validate_code(timed_code_main) is not None
    assert vs_main.validate_code(one_time_code_main) is not None
    assert vs_main.validate_code(one_time_code_main) is None
    assert vs_main.validate_code(one_time_code_main) is None

    print("\nSecondary Scope Validations:")
    assert vs_secondary.validate_code(timed_code_main) is not None
    assert vs_secondary.validate_code(one_time_code_main2) is not None
    assert vs_secondary.validate_code(one_time_code_main2) is None

    assert vs_secondary2.validate_code(timed_code_main) is not None

    assert vs_main.get_all_templates() == vs_secondary.get_all_templates()
    assert vs_secondary.get_all_templates() == vs_secondary2.get_all_templates()
    assert len(vs_main.get_all_templates().keys()) != 0
    assert len(vs_main.get_all_templates().keys()) == 2




if __name__ == "__main__":
    example_usage[0](get_app())

VS = {}


@closed_api_export
def init_scope(app=None, scope="Main"):
    if app is None:
        app = get_app(Name)
    if scope in VS:
        return VS[scope]
    vs = VerificationSystem(_namespace(app), scope=scope)
    VS[scope] = vs
    return Result.ok(vs)


@closed_api_export
def add_template(app=None, scope="Main", name="null",
                 usage_type="null",
                 max_uses=1,
                 valid_duration=None, **kwargs):
    if app is None:
        app = get_app(Name)

    # Add templates to different scopes
    return Result.ok(init_scope(app, scope).get().add_config_template(ConfigTemplate(
        name=name,
        usage_type=usage_type,
        max_uses=max_uses,
        valid_duration=valid_duration,  # 24 hours
        additional_params=kwargs,
    )))


@export(mod_name=Name, version=version, level=1, api=True, name="generate_api")
@closed_api_export
def generate(app=None, scope="Main", template_id=None):
    if app is None:
        app = get_app(Name)
    if template_id is None:
        return ""

    # Add templates to different scopes
    return Result.ok(init_scope(app, scope).get().generate_code(template_id))


@export(mod_name=Name, version=version, level=0, name="validate")
@open_api_export
def validate_api(app=None, scope="Main", code=None):
    if app is None:
        app = get_app(Name)
    if code is None:
        return ""

    return Result.ok(init_scope(app, scope).get().validate_code(code))


@closed_api_export
def all_templates(app=None, scope="Main"):
    if app is None:
        app = get_app(Name)

    return Result.ok(init_scope(app, scope).get().get_all_templates())


@closed_api_export
def reset_templates(app=None, scope="Main"):
    if app is None:
        app = get_app(Name)

    # Add templates to different scopes
    return Result.ok(init_scope(app, scope).get().reset_scope_templates())


from toolboxv2.utils.extras.base_widget import get_user_from_request

withe_list = ['root', 'loot']
scoped_withe_list = {}


@export(mod_name=Name, version=version, api=True,
        name="pannel", row=True, request_as_kwarg=True)
async def pannel(app=None, request=None, scope="Main"):
    if request is None:
        return Result.html("<h1>No access</h1><a href='/'>home</a>")
    if app is None:
        app = get_app(Name)

    user = await get_user_from_request(app, request)
    if user.name not in withe_list:
        return Result.html("<h1>No access not on with list </h1><a href='/'>home</a>")
    return Result.html(html_template)



html_template = """<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <title>Code Verification Admin Dashboard</title>
    <style>
        :root {
            --primary-color: #2c3e50;
            --secondary-color: #3498db;
            --background-color: #ecf0f1;
            --text-color: #333;
            --white: #ffffff;
        }

        * {
            margin: 0;
            padding: 0;
            box-sizing: border-box;
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Oxygen, Ubuntu, Cantarell, 'Open Sans', 'Helvetica Neue', sans-serif;
        }

        body {
            background-color: var(--background-color);
            color: var(--text-primary);
            line-height: 1.6;
        }

        .container {
            width: 90%;
            max-width: 1200px;
            margin: 0 auto;
            padding: 20px;
        }

        .dashboard {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 20px;
        }

        .card {
            background-color: var(--white);
            border-radius: 8px;
            box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
            padding: 20px;
            margin-bottom: 20px;
        }

        .form-group {
            margin-bottom: 15px;
        }

        .form-group label {
            display: block;
            margin-bottom: 5px;
            font-weight: bold;
        }

        .form-control {
            width: 100%;
            padding: 10px;
            border: 1px solid #ddd;
            border-radius: 4px;
        }

        .btn {
            display: inline-block;
            padding: 10px 15px;
            background-color: var(--secondary-color);
            color: var(--white);
            border: none;
            border-radius: 4px;
            cursor: pointer;
            transition: background-color 0.3s ease;
        }

        .btn:hover {
            background-color: #2980b9;
        }

        .btn-block {
            width: 100%;
        }

        .template-list {
            display: flex;
            flex-direction: column;
            gap: 10px;
        }

        .template-button {
            padding: 10px;
            background-color: var(--primary-color);
            color: var(--white);
            border: none;
            border-radius: 4px;
            cursor: pointer;
        }

        .generated-code {
            background-color: #f4f4f4;
            padding: 10px;
            border-radius: 4px;
            margin-top: 10px;
            word-break: break-all;
        }

        .hidden {
            display: none;
        }

        .templates-table {
            width: 100%;
            border-collapse: collapse;
        }

        .templates-table th,
        .templates-table td {
            border: 1px solid #ddd;
            padding: 8px;
            text-align: left;
        }

        .templates-table th {
            background-color: var(--primary-color);
            color: var(--white);
        }

        @media (max-width: 768px) {
            .dashboard {
                grid-template-columns: 1fr;
            }
        }
    </style>
</head>
<body>
    <div class="container">
        <h1 style="text-align: center; margin-bottom: 20px;">Code Verification Admin Dashboard</h1>

        <div class="dashboard">
            <!-- Template Creation Section -->
            <div class="card">
                <h2>Create New Template</h2>
                <form id="templateForm">
                    <div class="form-group">
                        <label>Template Name</label>
                        <input type="text" id="templateName" class="form-control" required>
                    </div>
                    <div class="form-group">
                        <label>Usage Type</label>
                        <select id="usageType" class="form-control">
                            <option value="one_time">One-Time Use</option>
                            <option value="timed">Timed Use</option>
                        </select>
                    </div>
                    <div class="form-group">
                        <label>Max Uses</label>
                        <input type="number" id="maxUses" class="form-control" min="1" value="1">
                    </div>
                    <div id="durationContainer" class="form-group hidden">
                        <label>Valid Duration (seconds)</label>
                        <input type="number" id="validDuration" class="form-control" min="0">
                    </div>
                    <button type="submit" class="btn btn-block">Create Template</button>
                </form>
            </div>

            <!-- Code Generation Section -->
            <div class="card">
                <h2>Generate Verification Code</h2>
                <div id="templateList" class="template-list">
                    <!-- Templates will be dynamically populated here -->
                </div>
                <div id="generatedCodeArea" class="hidden">
                    <div id="generatedCodeDisplay" class="generated-code"></div>
                </div>
            </div>

            <!-- Existing Templates Section -->
            <div class="card" style="grid-column: 1 / -1;">
                <h2>Existing Templates</h2>
                <table class="templates-table">
                    <thead>
                        <tr>
                            <th>Scope</th>
                            <th>Name</th>
                            <th>Usage Type</th>
                            <th>Max Uses</th>
                            <th>Valid Duration</th>
                            <th>Actions</th>
                        </tr>
                    </thead>
                    <tbody id="templatesTableBody">
                        <!-- Templates will be dynamically populated here -->
                    </tbody>
                </table>
            </div>
        </div>
    </div>

    <script>
        // API Interaction Functions
        const API_BASE = '/api/CodeVerification/';
        const params = new URLSearchParams(window.location.search);
        const scope = params.get('scope')

        async function fetchData(endpoint, method = 'GET', body = null) {
            try {
                const options = {
                    method,
                    headers: {
                        'Content-Type': 'application/json'
                    },
                    body: body ? JSON.stringify(body) : null
                };
                const response = await fetch(API_BASE + endpoint, options);
                return await response.json();
            } catch (error) {
                console.error('API Error:', error);
                alert('An error occurred while communicating with the server');
            }
        }

        // Event Listeners and Page Logic
        document.getElementById('usageType').addEventListener('change', (e) => {
            const durationContainer = document.getElementById('durationContainer');
            durationContainer.classList.toggle('hidden', e.target.value !== 'timed');
        });

        document.getElementById('templateForm').addEventListener('submit', async (e) => {
            e.preventDefault();
            const templateName = document.getElementById('templateName').value;
            const usageType = document.getElementById('usageType').value;
            const maxUses = document.getElementById('maxUses').value;
            const validDuration = document.getElementById('validDuration').value || null;

            try {
                const result = await fetchData(`add_template?scope=${scope}`, 'POST', {
                    scope,
                    name: templateName,
                    usage_type: usageType,
                    max_uses: parseInt(maxUses),
                    valid_duration: usageType === 'timed' ? parseInt(validDuration) : null
                });
                alert(`Template created with ID: ${result}`);
                loadTemplates();
            } catch (error) {
                console.error('Error creating template:', error);
            }
        });

        async function loadTemplates() {
            const templateList = document.getElementById('templateList');
            const templatesTableBody = document.getElementById('templatesTableBody');

            templateList.innerHTML = '';
            templatesTableBody.innerHTML = '';

            try {
                let templates = await fetchData(`all_templates?scope=${scope}`);
                templates = JSON.parse(templates);
                templates = templates.result.data
                Object.entries(templates).forEach(([templateId, template]) => {
                    // Generate Code Buttons
                    const templateButton = document.createElement('button');
                    templateButton.textContent = `${template.name} (${template.scope})`;
                    templateButton.className = 'template-button';
                    templateButton.addEventListener('click', async () => {
                        try {
                            const generatedCode = await fetchData(`generate_api?scope=${template.scope}&template_id=${templateId}`, 'GET');
                            document.getElementById('generatedCodeDisplay').textContent = generatedCode;
                            document.getElementById('generatedCodeArea').classList.remove('hidden');
                        } catch (error) {
                            console.error('Error generating code:', error);
                        }
                    });
                    templateList.appendChild(templateButton);

                    // Templates Table
                    const row = templatesTableBody.insertRow();
                    row.innerHTML = `
                        <td>${template.scope}</td>
                        <td>${template.name}</td>
                        <td>${template.usage_type}</td>
                        <td>${template.max_uses}</td>
                        <td>${template.valid_duration ? template.valid_duration + 's' : 'N/A'}</td>
                        <td>
                            <button class="btn" onclick="generateCodeForTemplate('${template.scope}', '${templateId}')">
                                Generate
                            </button>
                        </td>
                    `;
                });
            } catch (error) {
                console.error('Error loading templates:', error);
            }
        }

        // Initial load
        loadTemplates();

        // Helper function for generating code
        async function generateCodeForTemplate(scope, templateId) {
            try {
                const generatedCode = await fetchData(`generate_api?scope=${scope}&template_id=${templateId}`, 'GET');
                document.getElementById('generatedCodeDisplay').textContent = generatedCode;
                document.getElementById('generatedCodeArea').classList.remove('hidden');
            } catch (error) {
                console.error('Error generating code:', error);
            }
        }
    </script>
</body>
</html>"""
