function [X,Y,groups] = split_dataset(name,folder)
%SPLIT_DATASET Read Caltech101-20, NUS-Object, FOX, Emotions or Yeast.
%   X{v} has one row per sample. Y is samples by tasks with labels -1/+1.
%   Keep equal groups in the same fold. FOX groups use the image alone.
%   Pass the folder containing Caltech101-20.mat, FOX_*.mat, emotions.mat,
%   yeast.mat or the NUS-Object ground truth and low level features folders.
%   'caltech' retains all images, including negatives for all four classes.
%   'object' selects official Train rows positive for a retained class.
%   'object-all' includes the official Train rows with no retained labels.
%   'object-test' returns all official Test rows in the same task order.
%   Group IDs are local to each call.
%   'mirflickr' loads the 193-dimensional mir.mat from prepare_mirflickr.py.
%   'nus-scene' matches the paper dimensions. 'nus-scene-native' keeps
%   all 634 columns. See docs/COVERAGE.md for the reconstruction assumptions.
name = lower(char(name));
switch name
    case {'nus-scene','nus-scene-native'}
        mode = 'paper';
        if strcmp(name,'nus-scene-native'), mode = 'native'; end
        [X,Y,groups] = load_nus_scene(folder,mode);
        return
    case 'mirflickr'
        s = load(fullfile(folder,'mir.mat'),'data','target','viewdims');
        key = double(s.data);
        assert(isequal(size(key),[11262 193]) && all(isfinite(key(:))) && ...
            isequal(double(s.viewdims(:))',[150 43]),'Unexpected MIRFlickr descriptors.');
        assert(isequal(size(s.target),[8 11262]) && all(abs(s.target(:))==1) && ...
            isequal(sum(s.target>0,2)',[1350 3982 1077 3647 669 7849 3829 668]), ...
            'Unexpected MIRFlickr targets.');
        Y = s.target.'>0;
        X = {key(:,1:150),key(:,151:end)};
    case 'caltech'
        s = load(fullfile(folder,'Caltech101-20.mat'),'X','Y');
        % Convert the integer histogram before concatenating the six views.
        X = cellfun(@double,s.X(:).','UniformOutput',false);
        assert(isequal(cellfun('size',X,2),[48 40 254 1984 512 928]) && ...
            all(cellfun('size',X,1) == 2386),'Unexpected Caltech101-20 views.');
        % One-vs-rest tasks covering at least 5 percent of the 2386 images.
        Y = bsxfun(@eq,double(s.Y(:)),[1 2 3 7]);
        assert(isequal(sum(Y,1),[435 200 798 123]),'Unexpected Caltech101-20 classes.');
        key = [X{:}];
    case 'fox'
        im = load(fullfile(folder,'FOX_ImageFeatureNormalizedMat.mat'));
        tf = load(fullfile(folder,'FOX_TFIDF_Normalized.mat'));
        lab = load(fullfile(folder,'FOX_LabelMat.mat'));
        % Match AGILE's full-corpus FOX descriptor selection.
        img = im.imageFeatureNormalizedMat.';
        img = img(:,max(img,[],1) > min(img,[],1));
        txt = tf.TFIDF_Normalized.';
        keep = sum(txt > 0,1) >= 0.01 * size(txt,1);
        X = {img,full(txt(:,keep))};
        Y = lab.labelMat;
        key = img;
    case {'emotions','yeast'}
        s = load(fullfile(folder,[name '.mat']),'data','target');
        if strcmp(name,'emotions')
            d = 64;  % Timbre, rhythm
        else
            d = 79;  % Gene expression, phylogenetic profile
        end
        X = {s.data(:,1:d),s.data(:,d+1:end)};
        Y = s.target.';
        key = s.data;
    case {'object','object-all','object-test'}
        [X,Y] = loadObject(folder,name);
        key = [X{:}];
    otherwise
        error('split_dataset:UnknownDataset','Unknown dataset "%s".',name);
end
Y = 2 * full(double(Y)) - 1;
assert(size(Y,1) == size(key,1) && all(abs(Y(:)) == 1), ...
    'Expected one row of binary targets per sample.');

% Reindex sorted unique rows in first-appearance order on MATLAB and Octave.
[~,first,id] = unique(key,'rows','first');
[~,order] = sort(first);
rankByRow = zeros(numel(order),1);
rankByRow(order) = (1:numel(order)).';
groups = rankByRow(id);
end

function [X,Y] = loadObject(folder,name)
if strcmp(name,'object-test'), split = 'Test'; else, split = 'Train'; end
% The seven classes present in at least 5% of the official training rows.
tasks = {'birds','boats','flowers','rocks','sun','tree','vehicle'};
labels = cell(1,numel(tasks));
for t = 1:numel(tasks)
    file = fullfile(folder,'ground truth',[tasks{t} split '.txt']);
    labels{t} = load(file,'-ascii');
end
Y = [labels{:}];
keep = ~strcmp(name,'object') | any(Y,2);
Y = Y(keep,:);

featureDir = fullfile(folder,'low level features');
if ~exist(featureDir,'dir')
    featureDir = folder;  % Also accept Train_*.txt directly in folder.
end
views = {'CH','CM55','CORR','EDH','WT'};
width = [64 225 144 73 128];
X = cell(1,numel(views));
for v = 1:numel(views)
    file = fullfile(featureDir,[split '_' views{v} '.txt']);
    a = load(file,'-ascii');
    % The last column in each published feature file is zero padding.
    assert(size(a,1) == numel(keep) && size(a,2) == width(v)+1 ...
        && all(a(:,end) == 0),'Unexpected feature layout in %s.',file);
    X{v} = a(keep,1:width(v));
end
end
