from django import template

register = template.Library()


@register.filter
def get_item(mapping, key):
    """{{ dict|get_item:key }} for keys that aren't valid template identifiers."""
    try:
        return mapping.get(key)
    except AttributeError:
        return None
