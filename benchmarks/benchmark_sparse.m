function [result,evidence] = benchmark_sparse(X,Y,groups,seeds,fraction)
%BENCHMARK_SPARSE Compare terminal and guarded fits on grouped test rows.
% X is a row cell of aligned views, Y is samples by tasks with +/-1 targets.
% Use positive contiguous group IDs. Set fraction in (0,1] for an upper
% bound on the number of original features, excluding intercepts.
if nargin<4, seeds = 941:943; end
if nargin<5, fraction = 1; end
validateattributes(fraction,{'numeric'},{'real','finite','scalar','>',0,'<=',1});
validateattributes(seeds,{'numeric'},{'real','integer','nonnegative','<',2^32,'vector','nonempty'});
saved = rng;
restore = onCleanup(@() rng(saved)); %#ok<NASGU>
groups = double(groups(:));
n = numel(unique(groups));
if n<7 || ~isequal(unique(groups),(1:n)') || numel(groups)~=size(Y,1) || ...
        any(cellfun('size',X,1)~=size(Y,1))
    error('benchmark:Groups','Expected aligned samples in at least seven groups numbered 1 to n.');
end
rows = @(idx) cellfun(@(x) x(idx,:),X,'UniformOutput',false);
d = sum(cellfun('size',X,2));
limit = max(1,floor(fraction*d));
options = struct('maxFeatures',limit);
result = struct([]);
evidence = cell(1,numel(seeds));
for i = 1:numel(seeds)
    seed = double(seeds(i));
    rng(seed,'twister');
    [~,order] = sort(rand(n,1));
    rank = zeros(n,1);
    rank(order) = (1:n)';
    [pos,idx] = sort(rank(groups));
    b = floor(n*[.3 .6 .8]);
    l = idx(pos<=b(1));
    u = idx(pos>b(1) & pos<=b(2));
    v = idx(pos>b(2) & pos<=b(3));
    t = idx(pos>b(3));
    [m,r,ref] = SPLIT_sparse(rows(l),Y(l,:),rows(v),Y(v,:),options);
    best = r.final(r.selected);
    first = r.final(1);
    assert(best.eligible && all(best.counts<=first.counts));
    assert(best.active<=first.active && first.active<=limit);
    assert(best.acc>=first.acc && (isnan(first.auc) || best.auc>=first.auc));
    test = rows(t);
    small = cellfun(@(x,j) x(:,j),test,m.columns,'UniformOutput',false);
    assert(sum(cellfun('size',small,2))==best.active);
    [labels,s] = SPLIT_predict(m,test);
    [compact,sc] = SPLIT_predict(m,small,'selected');
    assert(isequal(labels,compact) && isequal(sc,s));
    z = split_map(test,m.map);
    direct = ([z{:}]/numel(z))*m.theta;
    assert(norm(s-direct,'fro')<=1e-10*max(1,norm(s,'fro')));
    [~,s0] = SPLIT_predict(ref,test);
    [a0,c0] = split_metrics(Y(t,:),s0,ref.threshold);
    [a,c] = split_metrics(Y(t,:),s,m.threshold);
    result(i).seed = seed;
    result(i).dimensions = d;
    result(i).requested = limit;
    result(i).referenceCounts = first.counts;
    result(i).counts = best.counts;
    result(i).referenceActive = first.active;
    result(i).active = best.active;
    result(i).selected = r.selected;
    result(i).iteration = m.iteration;
    result(i).referenceAUC = a0;
    result(i).referenceACC = c0;
    result(i).auc = a;
    result(i).acc = c;
    if nargout>1
        evidence{i} = struct('l',l,'u',u,'v',v,'test',t,'truth',Y(t,:), ...
            'model',m,'reference',ref,'report',r,'scores',s,'scores0',s0);
    end
    fprintf('Seed %d  active %d/%d  AUC %.6f  ACC %.6f\n',seed,best.active,d,a,c);
end
end
