function n = metricPairs(predicted,actual)
%METRICPAIRS Validate row or column task cells, allowing unequal task sizes.
if ~iscell(predicted) || ~iscell(actual) || ~isvector(predicted) || ...
        ~isvector(actual) || isempty(actual) || numel(predicted) ~= numel(actual)
    error('evaluation:Tasks','Provide one prediction and target cell per task.');
end
n = numel(actual);
for t = 1:n
    p = predicted{t};
    y = actual{t};
    if ~validVector(p) || ~validVector(y) || numel(p) ~= numel(y)
        error('evaluation:Samples', ...
            'Task %d needs equal-length, nonempty finite real vectors.',t);
    end
end
end

function ok = validVector(x)
ok = (isnumeric(x) || islogical(x)) && isreal(x) && isvector(x) && ...
    ~isempty(x) && ~any(isnan(x(:)) | isinf(x(:)));
end
