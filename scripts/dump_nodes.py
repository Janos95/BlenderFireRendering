import bpy
import json

def dump_tree(scene):
    data = {}
    if scene is None or scene.node_tree is None:
        return data
    data['nodes'] = []
    for node in scene.node_tree.nodes:
        info = {
            'name': node.name,
            'type': node.bl_idname,
            'label': node.label,
            'inputs': [socket.name for socket in node.inputs],
            'outputs': [socket.name for socket in node.outputs],
        }
        if node.bl_idname == 'CompositorNodeOutputFile':
            info['slots'] = []
            for slot in node.file_slots:
                info['slots'].append({'path': slot.path})
        data['nodes'].append(info)
    return data


data = dump_tree(bpy.context.scene)
print(json.dumps(data, indent=2))
